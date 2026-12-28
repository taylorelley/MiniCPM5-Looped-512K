# LoopV3 Plan: Dory2.0-Style Per-Request Dynamic Loops for `MiniCPM5-15B-A2.5B`

**Objectives:** A (primary) = beat stock at fixed token budgets on edge; C (stretch) = beat BF16 stock broadly. **Status:** Phase 1 reference + tests done (CPU, tiny model); Phase 0.3 audit done (CPU). See §6 progress log. **Branch:** `claude/happy-fermat-6sn0nx`.

**Goal:** One `.loopbin` v3 sidecar that lets each request pick a loop count `k ∈ {1,2,3,4}` over a looped middle block of the **unmodified** MiniCPM5 base weights. It ports Dory2.0's input injection, adaptive-delta state update, `(i, k)` loop conditioning and depth distillation. It does **not** port Gated DeltaProduct layers: MiniCPM5 keeps its own attention + MoE layers.

## Objectives

| | Objective | Measured as | Target |
|---|---|---|---|
| **A (primary)** | Beat stock MiniCPM5 **at a fixed token budget** on edge hardware | Dev-gate average at the `700` and `4K` caps, Q4_K_M + sidecar at the best `k`, against (i) stock Q4_K_M and (ii) **stock BF16 at the same cap** (`think_budget` ramp applied to both) | ≥ +10 pts over stock Q4 at `700`; beat stock Q4 at `4K` (v2 currently loses there on AIME 2026 and MATH-500); match or beat **BF16 stock at the same cap** at both caps |
| **C (stretch)** | Beat stock **BF16** MiniCPM5 broadly, at a large budget | Dev gates at a `16K` cap, plus the Blind Vault at release, against stock BF16 | ≥ +3 pts in at least two domains (code, science), with no domain worse than −1 pt |

A is the target this architecture fits: loops add compute without adding output tokens, and stock MiniCPM5 is tuned for long, unconstrained thinking. C competes with OpenBMB's own post-training (large-scale RL plus distillation from 22 specialist teachers). It needs stronger teachers, trainable base weights and far more compute, so it runs as a separate track (§2, Phase 9) that reuses A's infrastructure and doesn't block it.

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

### D6: Teachers
All on-policy distillation uses **full-vocabulary reverse KL on student rollouts**, which needs the teacher to share MiniCPM5's 130K tokenizer. No larger model with that tokenizer is public, and OpenBMB's specialist teachers aren't released.

| Teacher | Role | Track |
|---|---|---|
| **Stock MiniCPM5 BF16, under the same `think_budget` ramp as the student** | Primary teacher. Gives an exact, same-tokenizer target: "match BF16 at the cap". The frozen BF16 base is already in memory for training, so it costs one extra forward pass and no extra weights. | A |
| **Looped model at `k+1`** (ladder 1←2←3←4) | The only teacher that can push past stock, and only if looping works | A, C |
| **Verifiable rewards** (RL, Phase 6) | Exceeds BF16-at-cap by rewarding correct answers *within* the budget | A, C |
| **Stronger open models, per domain** (README table: Qwen3.8-27B leads on LiveCodeBench v6 90.3 vs 82.1 and GPQA 89.2 vs 84.4; figures not re-verified) | Verified, length-capped solutions, used only on prompts where BF16 MiniCPM5 fails at every `k`. Cross-tokenizer OPD (GOLD in TRL, or newer variants) only if that falls short. | C |

**The student's frozen base is the shipped Q4_K_M weights, dequantised (`looped/gguf_student.py`), never BF16.** With a BF16 student, the identity-initialised adapter would make student and teacher identical at step 0, so the distillation loss *and its gradient* would be exactly zero. With the Q4 student the loss starts at the quantisation gap, and the adapter is fitted to the weights it will run on (quantisation-aware by construction).

A teacher is used for a domain only if it passes the **teacher-strength check** (Phase 0.4). Long frontier traces aren't used in track A: earlier work in this repo found R1-style traces make timeouts worse at the token caps.

### D7: Trainable parameters
- **Track A:** the v3 adapter **plus LoRA on the attention and MoE weights of the recurrent layers from the start** of Phase 2, no longer only as the G2 fallback. Literature basis: a prior adapter-only retrofit got worse with more loops (Bae et al., as cited in arXiv 2511.07384), and LoRA-retrofitted loops gave modest gains (arXiv 2608.18171). It still ships inside the `.loopbin` sidecar, so the base GGUF stays untouched.
- **Track C:** LoRA on all 28 layers, or full fine-tuning. This gives up the untouched-base property: ship as a merged GGUF, or as a large delta sidecar. Full fine-tuning of a 15B MoE needs about 4× 80 GB GPUs (BF16 weights, gradients and Adam states).

### D8: Training data (prompts; responses come from the student on-policy)
| Domain | Source | License | Notes |
|---|---|---|---|
| Math, code, STEM knowledge, long-context | `openbmb/UltraData-RL-2609` (≈86K prompts with verifiable answers) | Apache-2.0 + upstream | Built for MiniCPM5-2B; the card forbids reposting it unchanged; its math draws on DAPO/DeepScaleR/DeepMath, so decontaminate against the Blind Vault |
| Tool use and agent format | `openbmb/UltraData-SFT-Agent-2609` (≈500K) | Apache-2.0 | Part of the 15B's own post-training; used as a format anchor (KL target), not to teach new skills |
| Abstention | `nvidia/Nemotron-RL-QA-Abstention-v1` | CC-BY-4.0, plus CC BY-SA 4.0 on some rows (kept per row) | Map `\boxed{[IDK]}` to the abstention format the eval suite expects |
| Multi-step reasoning | `nvidia/Nemotron-RL-ReasoningGym-v1` | CC-BY-4.0 | Procedural, compositional tasks, where depth should help; inspect before use |
| Existing curated mix | `docs/HF_RL_DATASETS_SPEC.md` | per row | Reuse as is |
| Hard math (track C) | `nvidia/Nemotron-SFT-Math-v4` problems | CC-BY-4.0 / CC-BY-SA-4.0 | Use the problems; length-cap any reference traces |

Every source passes the decontamination rules in `docs/HF_RL_DATASETS_SPEC.md` §5, extended to the Blind Vault.

**Built (2026-12-28), `looped/data/build_phase2_data.py`:** 20,000 train / 500 val prompts in about 5 minutes on CPU.

| Source | Train | Verifier |
|---|---|---|
| UltraData-RL math | 7,563 | `\boxed{}` vs answer |
| ReasoningGym (≤ 60 per task type) | 4,323 | the task's own scorer |
| UltraData-RL knowledge | 2,161 | multiple choice or short answer |
| Nemotron abstention | 2,162 | 1 / 0.3 (abstained) / 0 |
| UltraData-SFT-Agent (tool-use prefixes) | 2,161 | none (KL only) |
| UltraData-RL long-context (≤ 8K tokens) | 1,345 | short answer |
| UltraData-RL code (stdin/stdout) | 285 | runs the program on up to 12 tests |

- **Decontamination:** 17,517 eval items: the 42 gatekeeper tasks, all 12 Blind Vault benchmarks (fetched from the HF viewer) and the spec's blocklists. A prompt is dropped if it contains ≥ 25% of an eval item's informative 8-grams (at least two real words each, so runs of numbers can't match). Drops and examples are listed in `manifest.json`.
- **Gold self-check:** a record is kept only if its own answer scores 1.0 under its verifier, which removes malformed answers and unsupported scorers (e.g. ReasoningGym `rearc`). All 17,554 verifiable train records pass.
- **Licenses:** 2,216 abstention rows are CC BY-SA 4.0 (share-alike), the rest Apache-2.0 or CC-BY-4.0. UltraData-RL may not be redistributed unchanged, so `data/` is git-ignored.
- **Code is short of its 5% share** (UltraData code rows are megabytes of tests; 3 GB of reading gives 309 problems). Add the repo's existing function-level code mix (`docs/HF_RL_DATASETS_SPEC.md`) if code matters for a run.
- Long-context prompts need `--max-prompt 8192` in the trainer (default 1024 skips them).

### D9: Training hardware and efficiency (2× RTX 5090, 64 GB, PCIe)
- **Placement:** two separate frozen bases.
  - **Teacher:** stock BF16 (≈28 GiB), forward-only. Layers 0–23 on GPU0 (≈24 GiB), 24–27 plus the head on GPU1 (≈4 GiB), via `split_device_map`.
  - **Student:** Q4_K_M from the GGUF (`load_student_from_gguf`), all on GPU1: routed experts stay packed (≈8 GB) and are dequantised one layer at a time in the forward; the rest is BF16 (≈2.6 GB). Adapter, LoRA and the k-fold training activations also sit on GPU1 (≈16 GB free for them with checkpointing).
  - Only token ids and the teacher's final hidden states cross PCIe; the KL is computed on GPU1 from those, in chunks of the vocabulary.
- **Track C** is limited to LoRA (all layers); full fine-tuning doesn't fit.
- **Rollouts are the bottleneck** of on-policy training: PyTorch MoE decoding is slow. Order of fixes: (1) rollouts in PyTorch with the KV store for the pilot; (2) a minimal LoopV3 runtime in the llama.cpp engine (Phase 4.1 only, brought forward) for fast CUDA rollouts, with truncated importance sampling for the logprob mismatch; (3) optionally a vLLM model plugin.
- **Training-step kernels:** grouped-GEMM experts (`transformers` built-in), SDPA with the causal fast path when a chunk has no cached prefix, per-layer activation checkpointing, `torch.compile` on the loop body, and a chunked full-vocabulary KL that never builds the whole `[T, 130K]` logit tensor (Liger-style fused linear+KL).
- **Unsloth:** its speedups patch standard HF modules, which the LoopV3 forward bypasses, and the documented MiniCPM5 Unsloth path is single-GPU LoRA for the 1B model. Use it for the **no-loop control run** and possibly track C if it supports the 15B MoE on this setup; reuse its ideas (fused kernels, offloaded checkpointing) in the custom loop.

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
- **0.1b BF16 reference** (needs a GPU): stock BF16 on every dev gate at the `700`, `4K` and `16K` caps, with the same `think_budget` ramp. This is the yardstick for objectives A(ii) and C.
- **0.3 KV semantics audit.** Same prompts, greedy, current v2 adapter, with `-ub ∈ {1, 32, 512}` and early exit on/off. Record the max logit difference and the change in dev score. This confirms or refutes D2.
- **0.4 Teacher-strength check** (track C, and any non-MiniCPM teacher): on the dev prompts of each domain, compare the candidate's pass rate with stock BF16 at the same cap. Adopt a teacher for a domain only if it wins by more than the bootstrap CI.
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
- **Trainable:** the v3 adapter plus LoRA (r = 32) on the attention and MoE weights of the recurrent layers (D7).
- **Objective:** on-policy distillation, reusing the `train_loop_v2_opsd.py` pipeline. Student rollouts run under the token cap; the teacher is **stock BF16 under the same cap** (D6), plus a CE anchor on verified-correct traces (`--ce-weight`, default 0.1; both the looped and control runs use it). Each run gets its own `--out` directory (defaults `runs/p2-loop` / `runs/p2-noloop`; the trainer refuses a non-empty one), and `--init-adapter` is a weights-only warm start, not an exact resume. Prompts come from the D8 mix. Prefer this to off-policy SFT on external agent trajectories, which can pull a frozen-base model off-distribution.
- **Control run (required):** the same data, objective and LoRA, **without loops** (k = 1 only, no v3 adapter). Gains are credited to looping only where the looped model beats this control.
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
  - the best `k` beats the no-loop control run (above) by more than the CI, **and**
  - quality doesn't go down as `k` rises (k=3,4 ≥ k=2 − noise).
- **If G2 fails:** try, in order, (i) the wider loop range from 0.2, (ii) higher LoRA rank (64) and LoRA on the layers after the loop, (iii) a smaller `K = 2` or `3`. If all of them fail, stop LoopV3 and write up the negative result.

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
- **Budget-aware reward (objective A):** sample the cap per rollout from {`700`, `2K`, `4K`}, tell the model its budget, and count an answer correct only if it closes `</think>` and answers inside the cap. This is the stage meant to push the student *past* BF16-at-cap.
- Generate rollouts with the llama.cpp engine (`last_loop`, fast). Compute training logprobs in the reference (`per_loop`, or chunked `last_loop` if Phase 1.6 helped). Correct the mismatch with **truncated importance sampling**, and log the mismatch KL as a health metric.
- **Gate G6:** dual-budget wins over the Phase-5 checkpoint at each `k`, with no rise in cycle rate. **Objective A check:** the targets in the Objectives table are met on the dev gates.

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

### Phase 9 (stretch, objective C): broad gains over BF16 stock
Starts after G2 has shown that looping helps; it reuses the reference module, data pipeline and evals.
- **9.1 Teachers:** adopt per-domain teachers that passed Phase 0.4. First, generate verified, length-capped solutions only for prompts where BF16 MiniCPM5 fails at every `k`. Second, if that falls short, try cross-tokenizer on-policy distillation (GOLD in TRL first).
- **9.2 Trainable weights:** LoRA on all 28 layers (r = 64–128), then full fine-tuning if LoRA saturates (D7).
- **9.3 Recipe:** a curriculum that raises average `k` over training (arXiv 2511.07384), the k = 1 frozen-original KL kept (arXiv 2610.33517), then RL with the domain verifiers at a `16K` cap.
- **9.4 Scale:** plan in billions of tokens, not thousands of steps. The retrofit paper used about 50B tokens even for 1B models.
- **Gate G9:** objective C targets on the dev gates at a `16K` cap, then one sealed Blind Vault run at release.
- **Ship:** a merged GGUF (or delta sidecar) for C, released separately from the edge sidecar for A.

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
| D6–D8 | 2026-12-27 | Objective A primary, C stretch; BF16 stock under the same cap as the primary teacher; LoRA on the recurrent layers from Phase 2; D8 data mix; mandatory no-loop control run | User's choice of objectives; cross-tokenizer limits on outside teachers; retrofit literature (arXiv 2511.07384, 2608.18171, 2610.33517) |
| D10 | 2026-12-28 | Student base = dequantised Q4_K_M GGUF, teacher = BF16; adapter path made bit-exact with HF at init in bf16 | A BF16 student gives zero loss and zero gradient at init; real-model checks (bit-exact dequant vs `gguf`, tensor mapping vs BF16 at ≥0.996 cosine, packed = materialised experts) |
| G3 | — | *pending* | — |

## 5. Open questions
1. ~~Training hardware~~ Resolved: 2× RTX 5090 (D9). Track C full fine-tuning would need about 4× 80 GB GPUs; on this hardware C is LoRA-only.
2. Whether `K_max = 4` is worth it versus `K_max = 3`. A smaller `K` halves the unroll memory.
3. Whether `reasoning_effort` should map to `k`, to the think budget, or to both.
4. Whether hard early exit should come back in Phase 6+ as a learned per-token exit (Dory's exit gate already allows this in principle).

5. Which domains to target first in track C. The README table only shows clear teacher advantages in code and science.

## References
- NVIDIA, *Dory2.0 4B: A Looped Language Model That Teaches Itself*: https://research.nvidia.com/labs/nemotron/dory2.0/
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` model card (KV modes, loop overrides)
- *Dory1.0-4B: A Looped Normalized-GPT*, arXiv:2611.03998
- McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*, arXiv:2511.07384
- Shen et al., *One Model, Two Paths: Balancing Single-Pass and Looped Performance*, arXiv:2610.33517
- Popescu et al., *Looped Language Models Improve Compositional Tool Calling*, arXiv:2608.18171
- GOLD (General On-Policy Logit Distillation, cross-tokenizer), implemented in TRL
- This repo: `engines/patches/minicpm5-loop.h`, `engines/patches/minicpm5-moe.cpp`, `looped/adapter_format.py`, `looped/train_loop_v2_opsd.py`, `docs/PHASE11_TRAINING_RECIPE.md`

## 6. Progress log

| Date | Item | Result |
|---|---|---|
| 2026-12-27 | Phase 1.1/1.3/1.4/1.5 | `looped/loopv3_module.py`, `looped/loopv3_format.py`, `looped/tests/test_loopv3.py` (23 tests pass on CPU with a tiny random MiniCPM5-MoE from `transformers` 5.27). Covers stock-path parity with HF (U0), exact identity at init for every k (`per_loop`, `first_loop`), the `last_loop` non-identity (U1b), gradients reach every adapter tensor (U2) and can start from zero-init (U2b), v3 round-trip plus v1/v2 cross-rejection (U3), mixed-k batches (U4), chunk invariance (U5), and incremental decode (U7). |
| 2026-12-27 | Phase 1.2 | Not needed as custom code: `transformers` 5.x ships grouped-GEMM experts (`grouped_mm_experts_forward`); select it through the config's experts implementation when running the real model. |
| 2026-12-27 | Phase 0.3 | Done on CPU; see D2 and `benchmarks/results/phase0_kv_ubatch_audit.json`. Build notes: the pinned fork needs `liburing-dev`; `llama-server` fails to link on CPU (`llama_ui_find_asset` undefined, web-UI assets); `llama-perplexity` and `llama-cli` build fine. |
| 2026-12-27 | Size estimate | Full-size v3 (r=32, 6 recurrent + 10 output layers) has 8.29M params: ≈15.8 MiB in FP16. |
- **2026-12-28 — Phase 2 code ready for GPU (not yet run on real models).**
  - `looped/gguf_student.py`: Q4_K_M student from the GGUF. Dequant bit-exact vs `gguf-py`; mapping checked against BF16 layer-0/12 tensors fetched by range request (≥0.996 cosine, wrong-order controls ≈0); packed experts give identical output to materialised ones.
  - `LoopV3Model`: base LoRA (D7), two-GPU placement, `return_hidden`; adapter path now bit-exact with HF at init in bf16.
  - `looped/train_loopv3.py`: on-policy reverse KL to the BF16 teacher under the engine's thinking-budget rule, random k (10% pinned to 1), `--no-loop` control, per-k logging. CPU-tested on tiny models (zero loss when student base = teacher, loss falls on a fixed rollout, control run leaves the loop adapter untouched). 34 tests pass.
  - Not done yet: CE/verifier term, the D8 data pipeline, GPU memory/speed check.
- **2026-12-28 — D8 data pipeline built** (`looped/data/`: sources, decontamination, verifiers, builder). Trainer logs verifier reward per k and has an optional `--ce-weight` term on verified-correct own rollouts. 48 tests pass.
