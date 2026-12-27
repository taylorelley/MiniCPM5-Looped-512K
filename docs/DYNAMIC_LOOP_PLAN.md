# LoopV3 Plan: Dory2.0-Style Per-Request Dynamic Loops for `MiniCPM5-15B-A2.5B`

**Status:** Phase 1 reference + tests done (CPU, tiny model); Phase 0.3 audit done (CPU). See §6 progress log. **Branch:** `claude/happy-fermat-6sn0nx`.

**Goal:** One `.loopbin` v3 sidecar that lets each request pick a loop count `k ∈ {1,2,3,4}` over a looped middle block of the **unmodified** MiniCPM5 base weights. It ports Dory2.0's input injection, adaptive-delta state update, `(i, k)` loop conditioning and depth distillation. It does **not** port Gated DeltaProduct layers: MiniCPM5 keeps its own attention + MoE layers.

**What a successful k=1 must look like:** at step 0, every `k` is bit-identical to stock MiniCPM5. After training, `k=1` must be at least as good as stock, and quality must not go down as `k` goes up, on both the `700` and `4K` token caps.

---

## 0. Decisions and assumptions

### D1: KV cache mode, `last_loop` by default, `per_loop` only if a test justifies it

| | `last_loop` (current runtime behaviour) | `per_loop` |
|---|---|---|
| KV size vs. 28L stock (loop L12..L17) | 1× at any `k` | `1 + 6(k−1)/28`: 1.21× / 1.43× / **1.64×** at k=2/3/4 (2.07× at k=4 for a 10-layer block) |
| `512K` on `8 GB` devices | Unchanged (8.77 GiB NVMe KV file) | ≈14.4 GiB NVMe KV file at k=4; RAM headroom becomes tight on Jetson and M1 |
| Decode bandwidth | One cache read per loop | Same; only capacity differs |
| Accuracy (Dory2.0, measured) | ≈ −1.4 pts average at k=4 vs. `per_loop` | Reference |
| Engine work | Small (extend the current 2-pass runtime to `k ≤ 4`) | Large: virtual layer indices in the standard cache **and** the `--kvq` tiered and compressed store, plus snapshot format changes |
| Self-speculative `loop_draft` (k=1 draft, full-k verify) | Awkward: the draft's loop-1 K/V get overwritten | Natural: the verifier reuses the draft's cache |

**Decision:** ship `last_loop` as the default and the only mode in llama.cpp for LoopV3. Build `per_loop` (Phase 7) **only if** gate **G3** finds that:
- `per_loop` beats serving-faithful `last_loop` by more than **1.5 pts** on the dev-set average at any `k ∈ {2,3,4}` on the 4K cap, **or**
- self-speculative decoding becomes a priority for Stage 5.

Even then, `per_loop` would be an option for hosts with 16 GB or more. `last_loop` stays the edge default.

**Third candidate, `first_loop` (added after Phase 1):** loops ≥ 2 compute only queries and attend to the **loop-1** K/V of every token (current chunk included); only loop-1 K/V are ever written. Properties, all verified in the reference (`looped/loopv3_module.py`, tests U1/U5/U7):
- 1× KV at any `k`, and loops ≥ 2 skip their K/V projections, so they are slightly cheaper than in `last_loop`;
- **identical to stock at init for every `k`**, which `last_loop` is not (see D2);
- **chunk-invariant** (prefill and decode agree for any `-ub`), so it trains exactly in parallel with no train/serve gap;
- the committed cache equals the k=1 cache, so a k=1 `loop_draft` drafter shares it, which gives self-speculative decoding without `per_loop`.

The cost: later loops can't refresh keys and values, so later loops may be less expressive. Phase 3 measures all three modes. If `first_loop` is within 1.5 pts of `per_loop`, it replaces `last_loop` as the default.

**Caveat:** Dory2.0's 1.4-point gap is from a model pretrained with looping for 3.5T tokens. Our model is frozen-base plus adapters, so loop-2+ states may drift further from loop 1. The gap could be larger or smaller, so it must be measured, not assumed.

### D2: Facts that apply to both KV modes
- **A change of `k` invalidates cached K/V.** Conditioning uses `τ = i/k`, so a loop's K/V depend on `k`, not only on `i`. Prompt-cache and slot reuse must be keyed by `k`. Changing `k` mid-conversation means prefilling the context again.
- **`last_loop` can't be trained exactly in parallel.** With teacher forcing, loop `i` at position `t` needs the *final-loop* K/V of positions `< t`, which aren't computed yet. Training therefore runs with `per_loop` semantics (or a chunked approximation, see Phase 1.6), and the logprobs of on-policy rollouts generated with `last_loop` are slightly off-policy. We handle that with truncated importance sampling (Phase 6).
- **Prefill and decode semantics differ today.** I read this from `minicpm5-moe.cpp` and haven't run it yet; Phase 0.3 confirms it.
  - Inside a prefill ubatch, all of loop 1 runs before loop 2. Prompt tokens therefore see loop-1 K/V of earlier tokens in the same ubatch, which is `per_loop`-like behaviour.
  - Tokens from earlier ubatches, and all of decode, see overwritten final-loop K/V, which is `last_loop` behaviour.
  - Tokens where hard early-exit skipped Pass 2 leave loop-1 K/V behind.
  - Result: outputs can depend on `-ub` and on prompt length.

- **`last_loop` is not identity at init.** Loops ≥ 2 leave the state unchanged (β̂ = 0) but still overwrite the cached K/V, so chunked `last_loop` differs from stock at step 0 for k ≥ 2 (tiny model: max logit diff 0.16; test U1b). In a single parallel chunk it is exact, which is why training in `per_loop` hides this.
- **Phase 0.3 result (CPU, Q4_K_M, `s0240`):** the looped runtime adds only **+0.004–0.009 mean KLD** of `-ub` dependence on top of a large **kernel noise floor** (stock alone: 0.020–0.024 KLD vs. `-ub 512`, only 91–92% same top-1 token). The effect is real but small for `s0240`, whose pass-2 update is modest (`gs ≈ 0.21`). It should grow with LoopV3's larger loop ≥ 2 updates. Separately, **every eval must pin `-b`/`-ub`**, because even stock greedy outputs depend on them. See `benchmarks/results/phase0_kv_ubatch_audit.json`.

### D3: Retrofit, not pretraining
Dory2.0 learned looping during pretraining (3.5T tokens at k=1, then 3.5T tokens with mixed k), plus SFT and RL with mixed k. We train adapters only, so gains will be **smaller**. Current evidence from this repo is mixed:
- The 34L loop helps a lot at the 700-token cap.
- At the 4K cap it **loses** to stock on AIME 2026 (36.7 vs 56.7) and MATH-500 (82.0 vs 83.0).

LoopV3 therefore has an explicit kill gate (**G2**): `k=2` must beat `k=1` at the 4K cap, otherwise we stop and change course.

### D4: Assumptions to confirm
- **Training hardware:** unknown. The plan assumes **≥ 48 GB total GPU memory** (for example 2× 24–32 GB) for BF16 frozen weights (28 GiB) plus adapters, with gradient checkpointing for k=4 unrolls. With less memory, use a 4-bit frozen base for the forward pass (QLoRA-style) and expect a small train/serve gap.
- **Data:** keep the Stage-4 commercial-clean `Apache-2.0` lineage (`docs/HF_RL_DATASETS_SPEC.md`). Blind Vault rules stay as in `docs/PHASE11_TRAINING_RECIPE.md` §2: it is never used for selection, and is evaluated exactly once at release.

---

## 1. LoopV3 architecture (spec)

Notation:
- `L0..L(a−1)` is the input block, `La..L(b−1)` the recurrent block (default `a=12, b=18`, which Phase 0.2 confirms or changes), and `Lb..L27` the output block.
- `K = 4` is the maximum loop count.
- `RMS(x)` is per-head grouped RMS (`norm_groups=16`, as in v2).

```
h_in  = Input(x)                                   # L0..L(a-1), unconditioned
s_0   = h_in
c_i   = MLP_c([φ(i/k), φ(k/K)])  ∈ R^256            # φ = sinusoidal embedding
for i = 1..k:
    s̃_i = s_0                                       if i == 1      # exact identity
    s̃_i = rms_match(s_{i-1}, h_in) + α(c_i) ⊙ h_in  if i >= 2      # input injection + renorm
    r_i = Recurrent(s̃_i; c_i)                       # La..L(b-1) with FiLM + gated LoRA + router bias
    β̂_i = 1                                         if i == 1
    β̂_i = σ(G(s̃_i)) ⊙ e(c_i)                        if i >= 2      # token/channel gate × loop exit gate
    s_i = s_{i-1} + β̂_i ⊙ (r_i − s_{i-1})
logits = Output(s_k; c_k)                           # Lb..L27, conditioned on c_k
```

### Per-layer conditioning (recurrent layers, and output layers with `c_k`)
For each conditioned layer `ℓ`, the conditioning vector `c` produces:
- **FiLM on the pre-attention and pre-FFN norm outputs:** `n ← n ⊙ (1 + γ_ℓ(c)) + δ_ℓ(c)`
- **Gated low-rank correction on the layer output:** `+ σ(g_ℓ(c)) ⊙ B_ℓ A_ℓ n`, with rank `r ∈ {16, 32, 64}`, swept in Phase 2
- **Output scale before the residual add:** `(1 + ζ_ℓ(c))`
- **Router bias:** `router_bias_ℓ(c) ∈ R^160`, which replaces v2's per-pass `router.bias_delta`. It is added to the router **logits before the sigmoid**. v2 adds its delta to `e_score_correction_bias`, which only changes which experts are picked and never their weights, so it has **zero gradient** under backprop; that is why v2 tuned it with SPSA and RLVR. The logit-level bias changes the expert weights too, so it gets a gradient. The engine needs a matching hook in `build_moe_ffn` (Phase 4).

The weights are shared across loops; only `c` changes from loop to loop.

### Identity initialisation (exact, for every `k`, in `per_loop` and `first_loop`)
All of the following are zero-initialised:
- `γ, δ, ζ`
- `B_ℓ`
- the gate bias `g_ℓ`, made strongly negative only if `B` can't be zero-initialised
- `α`
- `e(c)` (the last layer is zero, so `β̂_{i≥2} = 0`)
- `router_bias`

With `β̂_{i≥2} = 0` the state is frozen after loop 1. Loop 1 is unconditioned at init, and the output block's FiLM is zero. So **every `k` reproduces stock 28L logits exactly at step 0**. This is unit test U1.

### What happens to the v2 components
| v2 component | LoopV3 | Rationale |
|---|---|---|
| WorkspaceEntry bridge (anchor interpolation) | **Replaced** by input injection + renorm + adaptive delta | Same purpose; Dory's form is conditioned on `k` |
| Entry/exit gates (`rank 16`) | **Subsumed** by `β̂_i` | The token gate `G` replaces them |
| Cross-pass mixer | **Dropped** initially | Ablate in Phase 2 if needed |
| LoopCD-Hidden extrapolation | **Dropped** | Doesn't fit the delta update |
| Router bias delta | **Kept**, now a function of `c_i` | MoE router drift across loops is the main MoE-specific risk |
| Post-`</think>` coda LoRA | **Optional** (flag), off by default | The output block's `c_k` conditioning covers most of its role |
| Think budget, anti-empty-answer guard, reasoning effort | **Kept** | `reasoning_effort` maps to a default `k` (low=1, medium=2, high=3, max=4) |
| Hard early-exit (cosine) | **Disabled** for v3 until Phase 5 | It creates mixed-loop K/V; revisit as a learned per-token exit |

**Size estimate** (H=2048, r=32, 6 recurrent + 10 output layers, d_c=256): the FiLM, gate and output-scale heads are about `16 × 256 × (5·2048)` ≈ 42M params if dense. Make them low-rank (`256 → 32 → H`) to get about 5M params, which is roughly 10–20 MiB in FP16. That is comparable to O-LoRA r=64 (20.85 MiB).

---

## 2. Phases

Each phase ends in a gate. **Dev gates** use the existing suites:
- `Full-42`, `hfval100`, `v4_dev32`, `hfval48`
- the 4K-cap `dev48` set
- all of the above at both the `700` and `4K` caps, **reported separately for each `k`**

**Noise:** one `dev48` item is about 2.1 pts. For decisions, also run 4 samples at `T=0.6` and report the paired mean ± bootstrap CI alongside greedy.

### Phase 0: Baselines and diagnostics (no new adapter code)
- **0.1 Baselines.** Re-run stock 28L, v2 `s0240` and `spsa_v1_loopv2` on every dev gate at both caps, with fixed `-ub` and the early-exit setting recorded. These are the reference numbers for everything below.
- **0.2 Loop placement study** (HF BF16, `looped/` tooling). Candidate ranges are `L8..L21`, `L10..L19`, `L12..L17` and `L14..L19`. For each layer, measure:
  - relative residual update `‖Δh‖/‖h‖`
  - CKA between adjacent layers
  - router entropy and load
  - training-free 2× repeat sensitivity: perplexity and dev accuracy with a plain re-run plus β=0.5 damping

  Pick the range that is most "iterative" (small, similar updates and high CKA) and robust to repeating, then weigh it against decode cost (6 layers: +21%/loop; 10 layers: +36%/loop).
- **0.3 KV semantics audit.** Same prompts, greedy, current v2 adapter, with `-ub ∈ {1, 32, 512}` and early exit on/off. Record the max logit difference and the change in dev score. This confirms or refutes D2.
- **Gate G0:** baselines are reproduced to within ±1 item of the README, the loop range is chosen, and the size of the `-ub` dependence is known.

### Phase 1: PyTorch reference and `.loopbin` v3 format
- **1.1** `looped/loopv3_module.py`: the §1 spec as a wrapper around the layers in `opsd_modeling_minicpm5_moe.py`. It takes `k` per sample in the batch and supports mixed `k` by masking `β̂ = 0` for `i > k_row`. In training this is safe because there is no shared cache.
- **1.2** Batch the expert matmuls in the HF MoE forward pass (grouped GEMM or sort-by-expert), because the Python expert loop will dominate k=4 unroll time.
- **1.3** `looped/adapter_format.py`: `VERSION_V3`. Same magic `MCPMLOOP`, a new tensor table (`v3.cond_mlp.*`, `v3.film.{ℓ}.*`, `v3.lora.{ℓ}.*`, `v3.gate.*`, `v3.exit.*`, `v3.alpha.*`, `v3.router.{ℓ}.*`), and config fields `k_max`, `d_cond`, `rank_cond`, `rank_lora`, `cond_output_block`, `kv_mode_trained`. A v1/v2 loader must reject v3 cleanly.
- **1.4 KV modes in the reference:**
  - `per_loop`: parallel and exact.
  - `last_loop_serving`: emulates the engine exactly. The prompt is prefilled in chunks of `n_ubatch`, with loops run one after another inside each chunk, and decoding is one token at a time with K/V overwrite. This is slow, and used for evaluation only.
- **1.5 Unit tests:**
  - **U1:** identity at init, with logits equal to stock 28L for k=1..4 in both KV modes (FP32 diff `< 1e-5`).
  - **U2:** gradients reach every adapter tensor.
  - **U3:** `.loopbin` v3 save → load round-trip.
  - **U4:** batches with mixed `k` match runs with a single `k`.
- **1.6 (optional)** A chunked-`last_loop` training approximation: previous chunks contribute final-loop K/V and the current chunk uses `per_loop`. This narrows the train/serve gap at roughly 2× training cost.
- **Gate G1:** U1–U4 pass, and a k=4 forward+backward step fits in memory at 8K sequence length.

### Phase 2: Stage 1, training with randomized `k` (adapters only)
- **Objective:** on-policy self-distillation, reusing the `train_loop_v2_opsd.py` pipeline, plus a CE anchor on verified-correct traces. Prefer this to off-policy SFT on external agent trajectories, which can pull a frozen-base model off-distribution.
- **Loop schedule:** following Dory, `k ~ U{1,2,3,4}` per microbatch, with **10% of microbatches pinned to `k=1`**. Add a KL-to-stock regulariser at `k=1` to protect the base behaviour.
- **Monitoring:**
  - expert load entropy per loop (alert if any loop collapses below 0.8× the stock entropy)
  - mean `β̂_i` per loop
  - `‖s_i − s_{i−1}‖` per loop
  - repeat or cycle rate
- **2a Pilot:** short run (≈200 steps) to check stability and sweep `r ∈ {16,32,64}`.
- **2b Main run.** Checkpoint every N steps and evaluate dev gates at k=1..4 using `per_loop` (fast) in the reference.
- **Gate G2 (kill gate):**
  - at the 4K cap, `k=2` beats `k=1` on the dev average by a margin outside the bootstrap CI, **and**
  - `k=1` is no worse than stock by more than 1 pt, **and**
  - quality doesn't go down as `k` rises (k=3,4 ≥ k=2 − noise).
- **If G2 fails:** try, in order, (i) the wider loop range from 0.2, (ii) LoRA on the attention and shared-expert weights of the recurrent layers, (iii) a smaller `K = 2` or `3`. If all of them fail, stop LoopV3 and write up the negative result.

### Phase 3: KV-mode decision experiment (closes D1)
- Using the G2 checkpoint, evaluate k=2,3,4 in the reference with **`per_loop`**, **`last_loop_serving`** (Phase 1.4) and **`first_loop`** on the dev gates at both caps. Use the same seeds and the same `-ub` as the engine.
- Also measure how much **chunked-`last_loop` fine-tuning** (Phase 1.6, a short run) closes the gap.
- **Gate G3, decision:**
  - **Gap ≤ 1.5 pts at every k:** stay with `last_loop`, skip Phase 7, and train later stages with 1.6 if it helped.
  - **Gap > 1.5 pts at any k:** schedule Phase 7 (`per_loop` for hosts with 16 GB or more) in parallel with Phase 5. `last_loop` stays the edge default.

  Record the numbers and the outcome in §4 of this document.

### Phase 4: Engine, LoopV3 runtime with `last_loop` and per-request `k` (can start after G1)
- **4.1 `minicpm5-loop.h`:**
  - load the v3 tensors
  - `build_cond(i, k)`, computed on the host as an input tensor of shape `[d_c, n_tokens]`, which allows per-row `k`
  - FiLM, gated LoRA and output scale hooks in `run_layer`
  - router bias from `c_i`
  - generalise the `num_passes` loop to `k ≤ 4` with the §1 entry/update logic
- **4.2 `--kvq`:** generalise the `il + 1000` pass encoding (`minicpm5-moe.cpp` ~L670) from "pass > 0" to a pass index, and generalise `build_ring_rb` sync to every re-pass.
- **4.3 Per-request `k`** (`server-oai.cpp`, slot state):
  - JSON field `n_loops` (1–4) on `/completion` and `/v1/chat/completions`
  - default from `LLAMA_MINICPM5_N_LOOPS`, or from `reasoning_effort`
  - the value is stored per slot
- **4.4 Cache correctness:**
  - add `k` to the prompt-cache and slot-reuse key
  - when a slot's `k` changes, invalidate its cache (`n_past = 0`)
  - add `k` to the snapshot header and refuse to load a snapshot with a different `k`
- **4.5 Batching with mixed `k`:** the first version **splits each server step into one `llama_decode` per `k` group**. This is correct and simple, at some cost in batching efficiency.
  - Running max-`k` with per-row masking is **unsafe in `last_loop`**: rows with `i > k_row` would still overwrite their K/V. It needs a per-row K/V write mask (`ggml_set_rows` restricted to active rows), so it is deferred to an optimisation pass.
- **4.6 Fixed semantics:** document and test "chunked prefill with `n_ubatch`, sequential decode with overwrite" as the official `last_loop` semantics. Benchmarks pin `-ub`, and the reference's `last_loop_serving` must use the same value.
- **4.7 Parity tests:** for the G2 checkpoint, compare engine (F32/BF16 build) logits with reference `last_loop_serving` on 32 prompts for each `k`. Require a top-1 match of at least 99.5% and a max logit diff below a tolerance set in Phase 0.3. Then check Q4_K_M + `.f16ovl` against the published dev numbers.
- **Gate G4:** parity passes on CUDA; Metal and Vulkan smoke tests pass; decode tok/s at k=1..4 is in line with the expected `+21%/loop` cost (6-layer block).

### Phase 5: Stage 2, depth distillation ladder
- On-policy distillation **1←2, 2←3, 3←4**:
  - the per-token advantage is `δ_t = log p^(k+1)(y_t) − log p^(k)(y_t)` on student rollouts
  - no gradient flows through the teacher
  - **the k=4 teacher is frozen at the Phase-2 weights** (a second adapter copy, so the base weights are shared)
- Use math and code prompts only, as Dory did. Keep the 10% k=1 pin and the KL-to-stock term.
- **Gate G5:** k=1 improves on the dev gates at both caps, k=4 changes by no more than −0.5 pts, and the rise in quality with `k` is preserved.

### Phase 6: Stage 3, GRPO with `k` assigned per prompt
- Assign `k` per prompt in a **4:1:1:1** ratio across k=1..4, with the existing difficulty-aware curriculum (`train_loop_v2_rlvr.py`). Rewards come from the existing verifiers (`benchmarks/v4_verifiers.py`) plus a penalty for repetition and cycles.
- Generate rollouts with the llama.cpp engine (`last_loop`, fast). Compute training logprobs in the reference (`per_loop`, or chunked `last_loop` if Phase 1.6 helped). Correct the mismatch with **truncated importance sampling**, and log the mismatch KL as a health metric.
- **Gate G6:** dual-budget wins over the Phase-5 checkpoint at each `k`, with no rise in cycle rate.

### Phase 7 (conditional on G3): `per_loop` KV and self-speculative `loop_draft`
- Allocate virtual attention layers `n_layer + n_rec·(K_max − 1)` in the standard KV cache and in the `--kvq` store. Map `(il, i) → virtual il`.
- Snapshot format v-next records the loop count for each layer.
- `loop_draft`: a k=1 draft of 3–4 tokens verified at the target `k`. The verifier reuses the draft's input-block **and loop-1** K/V, which only `per_loop` allows.
- Restrict this to hosts with 16 GB or more. Report the memory table at 10K, 128K and 512K for each `k`.
- **Gate G7:** the `per_loop` engine matches reference `per_loop` and recovers the G3 gap. `loop_draft` speedup is above 1.3× at batch 1.

### Phase 8: Release
- **One-shot Sealed Blind Vault** at both caps for the chosen `k` values, against stock 28L and v2 `s0240`.
- **Cross-device verification** using the same device matrix as v2.
- **Publish:**
  - `.loopbin` v3
  - updated patches
  - a k-vs-quality-vs-speed table
  - an `Apache-2.0` lineage statement

---

## 3. Risks

| Risk | Signal | Mitigation |
|---|---|---|
| Retrofit gives no gain from depth at the 4K cap (D3) | G2 fails | Wider range, LoRA inside the recurrent block, smaller `K`; stop if all fail |
| MoE router collapse in loops 2 and later | Expert-load entropy per loop | Router bias conditioned on `c_i`, a load-balance auxiliary loss on looped layers |
| `k=1` regresses from stock | Dev gates at k=1 | 10% k=1 pin, KL-to-stock, output-block FiLM capacity cap |
| Train/serve KV mismatch | Phase-3 gap, IS-ratio KL in Phase 6 | Chunked-`last_loop` training, TIS, `per_loop` fallback |
| Outputs depend on `-ub` | Phase 0.3 | Pin `-ub`; document the semantics (4.6) |
| Mixed-`k` batching corrupts KV | Parity test with mixed-`k` slots | Split by `k` group (4.5); masked writes only after tests pass |
| HF MoE too slow for k=4 unrolls | Step time | Grouped-GEMM experts (1.2), gradient checkpointing per loop |
| Sidecar size grows on edge devices | `.loopbin` size | Low-rank conditioning heads; FP16 storage |

## 4. Decision log

| ID | Date | Decision | Evidence |
|---|---|---|---|
| D1 | 2026-12-27 | `last_loop` default; `per_loop` only if G3 gap > 1.5 pts or self-speculative decoding is prioritised | Dory2.0 reports ≈ −1.4 pts for `last_loop` at k=4; `per_loop` costs 1.64× KV at k=4 plus a large `--kvq` rework |
| D1a | 2026-12-27 | Add `first_loop` as a third KV candidate in Phase 3 | Reference shows it is identity at init, chunk-invariant and 1× KV (tests U1/U5/U7) |
| D5 | 2026-12-27 | Router bias at logit level (pre-sigmoid), not on `e_score_correction_bias` | The selection-only bias has zero gradient |
| G3 | — | *pending* | — |

## 5. Open questions
1. Training hardware (affects D4 and how the base model is quantised during training).
2. Whether `K_max = 4` is worth it versus `K_max = 3`. A smaller `K` halves the unroll memory.
3. Whether `reasoning_effort` should map to `k`, to the think budget, or to both.
4. Whether hard early exit should come back in Phase 6+ as a learned per-token exit (Dory's exit gate already allows this in principle).

## References
- NVIDIA, *Dory2.0 4B: A Looped Language Model That Teaches Itself*: https://research.nvidia.com/labs/nemotron/dory2.0/
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` model card (KV modes, loop overrides)
- *Dory1.0-4B: A Looped Normalized-GPT*, arXiv:2611.03998
- This repo: `engines/patches/minicpm5-loop.h`, `engines/patches/minicpm5-moe.cpp`, `looped/adapter_format.py`, `looped/train_loop_v2_opsd.py`, `docs/PHASE11_TRAINING_RECIPE.md`

## 6. Progress log

| Date | Item | Result |
|---|---|---|
| 2026-12-27 | Phase 1.1/1.3/1.4/1.5 | `looped/loopv3_module.py`, `looped/loopv3_format.py`, `looped/tests/test_loopv3.py` (23 tests pass on CPU with a tiny random MiniCPM5-MoE from `transformers` 5.27). Covers stock-path parity with HF (U0), exact identity at init for every k (`per_loop`, `first_loop`), the `last_loop` non-identity (U1b), gradients reach every adapter tensor (U2) and can start from zero-init (U2b), v3 round-trip plus v1/v2 cross-rejection (U3), mixed-k batches (U4), chunk invariance (U5), and incremental decode (U7). |
| 2026-12-27 | Phase 1.2 | Not needed as custom code: `transformers` 5.x ships grouped-GEMM experts (`grouped_mm_experts_forward`); select it through the config's experts implementation when running the real model. |
| 2026-12-27 | Phase 0.3 | Done on CPU; see D2 and `benchmarks/results/phase0_kv_ubatch_audit.json`. Build notes: the pinned fork needs `liburing-dev`; `llama-server` fails to link on CPU (`llama_ui_find_asset` undefined, web-UI assets); `llama-perplexity` and `llama-cli` build fine. |
| 2026-12-27 | Size estimate | Full-size v3 (r=32, 6 recurrent + 10 output layers) has 8.29M params: ≈15.8 MiB in FP16. |
