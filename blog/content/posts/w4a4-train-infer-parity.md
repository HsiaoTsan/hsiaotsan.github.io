---
title: "Six root causes of train-infer mismatch in pure MXFP4 W4A4 RL"
date: 2026-12-08T01:00:00-05:00
draft: false
tags: ["Quantization", "Reinforcement Learning", "Large Language Models", "MXFP4", "Batch Invariance", "Ascend", "MoE"]
categories: ["Research"]
description: "Under pure MXFP4 W4A4, a rounding difference of one unit in the last place between rollout and actor amplifies across the 48 MoE layers of Qwen3-30B-A3B until RL breaks. Six independent root causes, each with a minimal reproducible example and a fix, take the 8k raw-probability mean absolute error from 0.0433 to 5.9e-7."
summary: "Getting the Qwen3-30B-A3B MoE model to machine-precision train-infer parity under pure MXFP4 W4A4: four operator-semantics mismatches, two batch-invariance violations, and the 200-step RL run that followed."
math: true
---

**Full technical report:** [PDF](/blog/papers/Qwen3_30B_A3B_W4A4_Train_Infer_Parity_Technical_Report_EN.pdf)

## TL;DR

In GRPO/PPO, the rollout engine and the actor share the *exact same weights* and are supposed to assign the same probability to the same token. They don't. Under **pure MXFP4 W4A4**, meaning 4-bit weights *and* 4-bit activations with no residual protection, the unpatched Qwen3-30B-A3B baseline sits at `Pearson = 0.931-0.941` with `KL ≈ 0.0557`, nowhere near the admission gate of `MAE < 0.005, Pearson > 0.999`. MAE here is the mean absolute error between the probabilities the two engines assign to the same token.

The reason this format is so unforgiving: [MXFP4](https://opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) stores 32 elements against a shared **E8M0** exponent, which only takes integer powers of two, and an **E2M1** mantissa with just 8 representable magnitudes. Adjacent bins are 25-50% apart. A difference of a single ULP anywhere (unit in the last place, the gap between two adjacent representable floating-point values) can push one element across a bin boundary, which shifts the block maximum, which rescales all 32 elements in the block. Then that happens again in the next of 48 layers, through nonlinear expert-routing boundaries.

Six independent root causes turned out to be responsible. Four are **operator semantic mismatches**; two are **batch-invariance violations**, where a kernel silently switches dispatch path based on how many rows or how long a sequence it was handed:

| § | Root cause | Class | Fix | Error if missing |
|---|---|---|---|---|
| 1 | MXFP4 rounding contract (`round` vs `rint`) | Quant semantics | Unify on `rint` end-to-end | 1-ULP midpoint flips × 48 layers |
| 2 | Fused SwiGLU + routing-scale ordering | Quant grid | `unfused_exact` + scale before FC2 | E8M0 grid misalignment |
| 3 | TP=8 vs TP=1 reduction truncation | Parallel reduction | FP32 reduce + deterministic collectives | 1-3 ULP per layer |
| 4 | Norm/RoPE re-fused by the graph compiler | Operator fusion | Unfuse + drop 3 passes + shared RoPE | 8k position phase drift |
| 5 | Router Linear & `SoftmaxV2` shape switch | **Batch invariance** | Pad small `M` on both sides | `MAE = 0.03322` on packed rows |
| 6 | FlashAttention length kernel A/B & paged decode | **Batch invariance** | Q-chunk ≤1024 + contiguous shadow KV | `MAE = 0.0433` past 2k |

Fixing all six takes the 8k raw-probability MAE from `0.0433` to **`5.89 × 10⁻⁷`** (median over the first 171 steps), `Pearson = 1.000000`, perplexity ratio `1.00000024`. That is about a **79,000× reduction**, at a cost of roughly `+13 ms` per step and 15 GiB of pre-allocated HBM. (That 15 GiB buys a mirrored KV cache, and a [replacement decode kernel](#root-cause-6-flashattention-switches-kernels-on-sequence-length) now removes the need for it.) On top of that parity, 200 steps of formal DAPO 8k GRPO lifted accuracy from 0.4375 to 0.7500 on a held-out set of 64 problems that stayed the same throughout.

![8k raw-probability MAE before and after](/blog/images/w4a4-parity/fig1_mae_comparison.svg)

*Figure 1: 8k raw-probability MAE by ablation stage (log scale). Any single unfixed root cause breaches the 0.005 gate on its own.*

---

## Why parity matters more at W4A4 than anywhere else

Train-infer mismatch is a known nuisance in RL post-training. [Yao et al.](https://fengyao.notion.site/off-policy-rl) put the problem plainly: pairing one engine for rollouts with another for training quietly turns on-policy RL into off-policy RL, because the two assign different probabilities to the same token under identical weights. The importance ratio that PPO-family algorithms compute assumes the behavior policy that generated a trajectory is the policy you think it is. When rollout and actor disagree about $\log \pi(a \mid s)$, that ratio is wrong in a way no clipping threshold can repair.

The usual remedy is to correct the ratio rather than remove the gap: **truncated importance sampling** (TIS) reweights each token by the rollout-to-actor probability ratio, capped at a threshold, and [the work that introduced it](https://neurips.cc/virtual/2025/126728) shows it holds up even under aggressive rollout quantization. Follow-up work refines the estimator ([calibrated importance sampling](https://arxiv.org/abs/2609.32444), [adaptive schemes for quantized RL](https://arxiv.org/abs/2605.13907)) or measures how far such corrections get you against a [mismatch-free reference](https://arxiv.org/abs/2605.14220). We use TIS here too. But it compensates for a gap whose cause it cannot see, and the wider the gap, the harder it has to work. This post is about closing the gap instead.

At BF16 the disagreement is usually small enough to ignore. At W4A4 it is not, and the amplification mechanism is specific to block floating point. Write the MXFP4 quantizer for a block $b$ of 32 elements as a shared scale $s_b = 2^{k}$ with $k \in \mathbb{Z}$, times an E2M1 code on the grid $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$. Two consequences follow:

1. **Quantization is not linear in scalar multiplication.** For a scalar $p$ that is not a power of two, $Q(p \cdot h) \neq p \cdot Q(h)$, because multiplying by $p$ can move the block maximum across a power-of-two boundary and change the step size for every element in the block. This is exactly root cause 2.
2. **One flipped element changes 31 others.** Because $s_b$ is derived from $\max_i |x_{b,i}|$, a 1-ULP perturbation of the block max re-quantizes the whole block.

Stack 48 layers of that, add top-8 routing over 128 experts where a tie-break can send a token to a different expert entirely, and a discrepancy that starts at $10^{-8}$ does not stay there.

---

## Root cause 1: the rounding contract

MXFP4 has 8 non-negative levels, so the midpoints sit at scaled values 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, and tensors hit them constantly. TE-NPU training uses IEEE 754 ties-to-even (`rint`). Weight-sync export, the vLLM linear path, and MoE EP prepare all hardcoded `round_mode="round"`, which is ties-away-from-zero.

So `0.75 → 0.5` on one side and `0.75 → 1.0` on the other. One tie lands the quantized value a full code point away, a relative step of 0.5 to 1.0.

Run both contracts over the same block and compare the packed bytes:

```python
import torch, torch_npu

# A 32-element block sitting exactly on E2M1 midpoints
x = torch.tensor([[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] * 4],
                 dtype=torch.bfloat16, device="npu")

# Rollout side as shipped: ties away from zero
q_round, _ = torch_npu.npu_dynamic_mx_quant(
    x, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round")

# Actor side, and what both sides should use: ties to even
q_rint, _ = torch_npu.npu_dynamic_mx_quant(
    x, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="rint")

print("packed byte diffs:", int((q_round != q_rint).sum().item()))  # non-zero
```

The fix is a one-line change in three places, plus disabling the Randomized Hadamard Transform everywhere (`W4A4_WITH_RHT=0`) so the two sides don't apply implicitly different rotation matrices.

---

## Root cause 2: fused SwiGLU and *when* you multiply the routing weight

Two independent problems live in the MoE block.

**The fused kernel is an approximation.** `npu_grouped_matmul_swiglu_quant_v2` folds GMM1, an approximate SiLU, the gating multiply, and dynamic quantization into one kernel. Its internal precision is not equivalent to the actor's explicit BF16 `F.silu(gate) * up` followed by a separate `rint` quantization. Unfusing it was necessary but not sufficient.

**The routing weight is applied on the wrong side of the quantizer.** Megatron's `TEGroupedMLP` multiplies the routing probability $p$ into the activations *before* quantizing for `linear_fc2`. Native vLLM-Ascend quantizes first, runs GMM2, and multiplies $p$ afterward in `token_combine`. By the non-linearity above, these are not the same computation whenever $p$ is not a power of two, which is always.

```python
y_actor_pre    = mx_mm(h * p, w)   # Megatron: scale, then block-32 quantize
y_rollout_post = mx_mm(h, w) * p   # vLLM: quantize, GEMM, then scale
# max_abs_diff: non-zero, up to several BF16 ULPs
```

Moving the multiply before FC2 quantization has to happen without a CPU sync, or `PIECEWISE` ACLGraph capture breaks. The approach: allocate a static `n_buf + 1` buffer in `token_dispatch`, route invalid indices into the trailing overflow slot with a single `scatter_`, map `topk_weights` onto the permuted rows, and replace the combine weights with a 0/1 validity mask.

---

## Root cause 3: reduction precision across asymmetric parallelism

Rollout runs `TP=8, EP=8`; the actor runs `TP=1, EP=8`. With `TP=1`, the actor accumulates the entire K dimension in one FP32 Cube accumulator and rounds to BF16 exactly once. With `TP=8`, each rank was truncating its K/8 partial sum to BF16 *before* the AllReduce, which adds eight extra mantissa truncations and then a BF16 reduction tree on top. The same thing happened accumulating 8 expert outputs in `npu_moe_token_unpermute`.

```python
ref_actor_tp1 = partials_fp32.sum(dim=0).to(torch.bfloat16)   # actor TP=1: sum in FP32, cast once
out_bf16_ar   = partials_fp32.to(torch.bfloat16).sum(dim=0)   # rollout TP=8: cast per rank, then sum
# many elements off by 1-3 ULPs
```

Promoting both `o_proj` and `token_combine` to FP32, putting the collective library in deterministic mode so the reduction order is fixed (`HCCL_DETERMINISTIC=True` here; NCCL and RCCL have equivalents), and casting back once afterward closes it. It is registered as a custom op (`w4a4_fp32_all_reduce_to_bf16`) to stay capturable.

---

## Root cause 4: the graph compiler silently re-fuses what you unfused

Three separate issues, one theme.

`npu_add_rms_norm_bias` differs by 1 ULP from an explicit `residual + x` followed by `npu_rms_norm`. Fine, so unfuse it in Python. Except that during `torch.compile`, `GraphFusionPassManager` pattern-matches the unfused graph and puts the lossy fused kernel right back. **The Python-level fix was being silently reverted at graph-capture time.** Three passes have to be removed explicitly from both the config *and* `GraphFusionPassManager.configure`: `AddRMSNormQuantFusionPass`, `QKNormRopeFusionPass`, `MulsAddFusionPass`.

This is the failure mode I'd most expect to bite someone else. The code reads correctly, the unit test on the eager path passes, and the compiled graph does something different.

The third issue is RoPE: computing `base ** (arange/dim)` on CPU versus NPU gives tail-bit differences in the frequency table, which matter little at `pos = 10` and a great deal at `pos = 8191`. Moving rollout's `_compute_cos_sin_cache` onto NPU with Megatron's exact FP32 formula, and putting both sides on `torch_npu.npu_rotary_mul(..., "half")`, gives 0-ULP alignment. It also happens to make rollout RoPE **3.2 ms/step faster**.

---

## Root cause 5: the router is not batch-invariant

Here is where it stops being about quantization semantics and starts being about hardware dispatch.

The general phenomenon is not new. Thinking Machines Lab's [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) traced run-to-run nondeterminism in serving to kernels that lack **batch invariance**: change how many rows arrive together and the arithmetic changes with them. Floating-point noise and GPU concurrency, the usual suspects, turn out to be the wrong place to look. Their prescription is to make RMSNorm, matmul, and attention batch-invariant, at some cost in kernel speed. What follows is the same disease in a setting where you cannot look away from it, since an RL trainer compares two engines token by token and gates on the result.

Re-scoring the *exact same* 64 trajectories two ways, the actor with dynamic sequence packing on versus singleton scoring, gave different answers. Singleton rows came in at `MAE ~ 1e-8`. The 32 rows that got packed into 2-sequence micro-batches came in at `MAE = 0.03322`.

Same weights. Same tokens. Different row count in the batch.

On the stack we measured, neither core router operator is invariant along the row dimension `M`:

- **FP32 router `Linear`** switches GEMM tiling at `M = 256`. Rollout decode runs `M = 1..64`; actor packed micro-batches run well above 256. Different accumulation order, 1-ULP logit divergence.
- **`SoftmaxV2`** switches vector-core tiling at `M = 384/512` (observed as a 10-block vs 64-block launch) on exactly the `(M, 8)` shape Qwen3-MoE's top-8 normalization uses. The 1-ULP routing-weight difference then perturbs the FC2 quantization scale, which is root cause 2's non-linearity again, and amplifies through 48 layers.

The fix is blunt and works: zero-pad small-`M` inputs on *both* sides so every decode batch, singleton sequence, and packed micro-batch lands on the same kernel. `pad ≥ 256` for the linear, `pad ≥ 384` (rollout) / `≥ 512` (actor) for softmax, slice back immediately. Cost: under 0.1 ms across 48 layers. Rollout routing is also replaced with Megatron's exact ordering (`topk` then `softmax`), since `npu_moe_gating_top_k(renorm=1)` carries its own ~6e-8 drift.

---

## Root cause 6: FlashAttention switches kernels on sequence length

After fixing norm, MoE, and routing, position-bucketed diagnostics showed prefill (`t=0`) nearly exact at `1.99e-4` while `t = 2..8191` sat at `0.0412-0.0418`. That pointed at paged decode. Adopting a shadow KV cache got 1k sequences to 0-ULP, and then 2k and 8k jumped straight back to `0.0433`.

A binary search over `q_len` on a single NPU found it. `npu_fusion_attention("TND", sparse_mode=3)` dispatches **Kernel A** for `q_len ≤ 1408`, whose online-softmax rescaling and V-accumulation order are bit-identical to rollout's SBH decode. At `q_len ≥ 1536` it switches to **Kernel B**, and the 1-ULP difference it introduces, on early tokens rather than only late ones, cascades to nearly 9× the gate.

```python
# Full-length 2048 -> Kernel B
o_full  = npu_fusion_attention(q, k, v, ..., actual_seq_qlen=[2048])[0]
# Q-chunked <=1024 -> locked on Kernel A
o_chunk = cat([fa(q[:1024], k[:1024], v[:1024]), fa(q[1024:], k[:2048], v[:2048])])
```

So: chunk the actor's Q into blocks of 1024 paired with prefix KV, which keeps all of 0..8191 on Kernel A, preserves autograd, and costs `+12.6 ms` across 48 layers.

The paged-decode half is separate. vLLM's PagedAttention schedules split-KV reductions over non-contiguous physical blocks, and its accumulation tree varies with concurrency, block-table fragmentation, and sequence length, none of which the actor's contiguous reduction knows about.

**What the numbers below were measured with.** The first fix was to stop using the paged layout for scoring at all: pre-allocate a contiguous `(S_max=10240, B_max=64, d_kv=128)` shadow KV buffer per layer, mirror the cache into it, and read it with the same contiguous kernel the actor uses. Each decode step writes only the new K/V rows with a zero-sync `npu_scatter_nd_update_` (~16 KB, 0.64 ms across 48 layers) and feeds a zero-copy slice into `npu_fusion_attention("SBH")`. It reaches 0-ULP, and it eliminates the allocator fragmentation (`EL0004`) that dynamic concat was causing. It also costs a fixed 15.0 GiB across 48 layers, which pushes vLLM's `gpu_memory_utilization` down to 0.26 and confines graph capture to `PIECEWISE` instead of `FULL_DECODE_ONLY`.

**What replaces it.** Mirroring the cache routes around the problem rather than fixing it: paged decode is still not batch-invariant, we just stopped asking it to be. The better answer is a decode kernel whose reduction order is fixed by construction. `paged_decode_attn_bk128_cube`, a custom AscendC operator, reads vLLM's native paged KV cache in place and reduces it in fixed `BK=128` chunks, which makes it bit-exact against the actor's `FA(TND)` with no second copy of the cache. That returns the 15.0 GiB, lifts the memory-utilization ceiling, allows `FULL_DECODE_ONLY` capture, and runs faster than the native paged kernel it replaces: **2.70×** at `L=1024` and **1.24×** at `L=3200`.

The caveat matters, so it goes here rather than in a footnote: that operator has passed single-device bit-exactness and performance checks only. Its 8-device end-to-end validation has not run yet, so everything in the Results section below is still the shadow-KV build.

---

## Results

| Stage | Valid tokens | prob MAE | Pearson | Gate |
|---|---|---|---|---|
| Unpatched pure W4A4 baseline | 1.02M-2.05M | n/a | 0.9310-0.9410 | FAIL |
| Missing shadow KV only | 458,651 | 0.0418 | 0.9460 | FAIL |
| Missing router padding only | 32/64 seqs | 0.03322 | n/a | FAIL |
| Missing actor Q-chunk only | 131,072 | 0.0433 | n/a | FAIL |
| Full fix · 8k singleton | 439,182 | 5.68 × 10⁻⁷ | 0.9999999999955 | PASS |
| Full fix · 8k dynamic packing | 436k-491k | 5.69-6.05 × 10⁻⁷ | 0.9999999999958 | PASS |
| **Formal RL median, first 171 steps** | ~320k-450k/step | **5.89 × 10⁻⁷** | 1.000000 | PASS |

Each root cause breaches the gate on its own, which is why this took six fixes rather than one. There was no single dominant term to find.

The overhead is small. Q-chunked attention adds 12.6 ms per 48 layers (under 0.2% of the ~6.5 s log-prob recompute); router padding adds under 0.1 ms; unified RoPE *saves* 3.2 ms. Shadow KV costs a fixed 15.0 GiB, which the replacement decode kernel described above gives back. Warm 8k DAPO steps land at **267-273 s**, inside the 300 s gate, with zero graph recaptures.

![200-step convergence on the held-out evaluation set](/blog/images/w4a4-parity/fig2_convergence.svg)

*Figure 2: 200 formal DAPO 8k GRPO steps on 8× Ascend 950DT. Accuracy on the fixed 64-problem evaluation set: 0.4375 at step 10, first reaching 0.7500 at step 120, and finishing at 0.7500 (48/64) at step 200.*

The run holds its gains rather than peaking and decaying: after the step-120 high it sits between 0.6719 and 0.7344 for eighty steps, then closes at 0.7500. The RL setup itself: seed 42, 16×4 natural-EOS rollout, 427.59 GB synchronous checkpoints every 10 steps, and a cross-node cold resume at step 160 that came back at `MAE = 5.94e-7` on its first admission check.

---

## What this does *not* cover

Worth being explicit, because the fixes above are tuned to specific kernel thresholds:

- **The thresholds belong to one kernel stack and one accelerator.** `M = 256`, `M = 384/512`, `q_len = 1408/1536` are boundaries we measured, and nothing documents them or guarantees they survive. Upgrading the runtime or changing hardware means re-measuring all of them; the exact versions we locked are in the PDF. Backbone GEMMs and RMSNorm still use stock kernels rather than fixed-split-K batch-invariant replacements.
- **Shadow KV is sized for `B_max=64, S_max=10240`.** Prefix caching, chunked prefill, or concurrency above 64 fall back to untested paths. The `paged_decode_attn_bk128_cube` operator that supersedes it has been verified on a single device only; until the 8-device run lands, treat its numbers as provisional and the shadow-KV build as the one these results describe.
- **Topology is pinned.** Multi-node, actor `TP > 1` or `PP > 1`, and `EP ≠ 8` are unverified; the zero-AllGather weight sync assumes actor `EP == rollout EP`.
- **Architecture is pinned.** MLA attention, dense models, shared-expert MoE, `moe_router_pre_softmax=True`, and contexts beyond 10240 are all unvalidated.
- **One outlier remains unexplained.** Across the first 171 steps the median is 5.89e-7, but a single step hit `MAE = 0.01023` (`Pearson = 0.9887`). Offline replay of whatever triggered it, perhaps an extreme routing tie or a boundary sequence length, is still open.

---

## The part that generalizes

Most of this report is specific to one hardware stack. One thing isn't.

Four of the six root causes are the kind of bug you'd expect: two sides of a system implementing nominally the same math with different rounding, different fusion, different reduction order. You find those by bisecting layer by layer until the tensors stop matching.

The other two are not that. The router and attention kernels were *correct*. They just computed a slightly different correct answer depending on how many rows you handed them. Nothing in the source on either side is wrong. Batch invariance is an assumption RL training makes everywhere and almost never states: that scoring a sequence alone and scoring it inside a packed micro-batch are the same operation. At BF16 you can get away with not checking. At W4A4, with block-32 shared exponents amplifying every tail bit, you cannot.

If you are chasing train-infer mismatch and the per-layer bisection keeps coming up clean, try scoring the same sequence at two different batch shapes before you look anywhere else.

---

## References

**Train-inference mismatch in RL post-training**

1. F. Yao, L. Liu, et al. [*Your Efficient RL Framework Secretly Brings You Off-Policy RL Training*](https://fengyao.notion.site/off-policy-rl). 2025. The post that named the problem and proposed truncated importance sampling.
2. [*On the Rollout-Training Mismatch in Modern RL Systems*](https://neurips.cc/virtual/2025/126728). NeurIPS 2025. TIS as a correction, including under quantized rollouts.
3. [*Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference*](https://arxiv.org/abs/2605.14220). arXiv:2605.14220. Isolates mismatch as a cause of RL collapse by building a reference with none.
4. [*Rethinking Training-Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It*](https://arxiv.org/abs/2609.32444). arXiv:2609.32444. Calibrated importance sampling as an alternative to TIS.
5. [*AIS: Adaptive Importance Sampling for Quantized RL*](https://arxiv.org/abs/2605.13907). arXiv:2605.13907. Varies correction strength per batch under quantized rollouts.

**Batch invariance and determinism**

6. Thinking Machines Lab. [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). September 2025. The reference statement of the batch-invariance problem, with batch-invariant RMSNorm, matmul, and attention kernels.
7. [*LLM-42: Enabling Determinism in LLM Inference with Verified Speculation*](https://arxiv.org/abs/2601.17768). arXiv:2601.17768. Argues batch-invariant kernels are too costly to sustain in serving and proposes an alternative.

**Formats, models, algorithms**

8. Open Compute Project. [*Microscaling Formats (MX) Specification v1.0*](https://opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf). September 2023. Defines MXFP4: E2M1 elements with a shared E8M0 scale per 32.
9. Qwen Team. [*Qwen3 Technical Report*](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Qwen3-30B-A3B: 48 layers, 128 experts, top-8, no shared expert.
10. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). arXiv:2402.03300. Introduces GRPO.
11. Q. Yu et al. [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476). arXiv:2503.14476. The RL recipe used here.

**Related work of mine**

12. [*Decomposing MXFP4 Quantization Error for LLM Reinforcement Learning*](/blog/posts/mxfp4-quantization-error-decomposition/). arXiv:2605.20402. Why MXFP4 error is three mechanisms rather than one, and what each breaks.
13. [*A-3PO: Accelerating Asynchronous LLM Training with Staleness-aware Proximal Policy Approximation*](/blog/posts/a3po-efficient-async-llm-training/). arXiv:2512.06547. The other direction on the same problem: living with a gap instead of closing it.

---

*Full report with all nine annotated diff listings, six minimal reproducible examples, and complete benchmark tables: [PDF](/blog/papers/Qwen3_30B_A3B_W4A4_Train_Infer_Parity_Technical_Report_EN.pdf).*
