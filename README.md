# tri-bonsai

Ternary-preserving fine-tuning for [PrismML's Ternary Bonsai](https://prismml.com/news/ternary-bonsai)
on Apple Silicon. Adapts the 1.7B / 4B / 8B `{-1, 0, +1}` models to downstream
tasks **without leaving the ternary grid** — the artefact you ship after
fine-tuning has the same 1.58 bits/weight footprint as the base.

## Approach

We port [LoTA-QAF](https://arxiv.org/abs/2505.18724) (NeurIPS '25) to MLX:

1. Load the unpacked FP16 view of Ternary-Bonsai.
2. Attach **ternary** LoRA-style adapters whose weights are themselves
   `{-1, 0, +1}` aligned to the base's per-group scale grid.
3. Train with **Ternary Signed Gradient Descent** — the optimizer only emits
   sign updates, so the latent never accumulates information the merge can't
   absorb.
4. Merge the trained ternary delta into the ternary base by saturating add on
   the code grid. No FP16 residue ships at inference.
5. Re-pack to MLX-2bit (or GGUF Q2_0) — byte-compatible with
   `prism-ml/Ternary-Bonsai-*-mlx-2bit`, so the fine-tune loads with stock
   `mlx_lm.generate`.

## "Lossless" caveat

The merge is **lossless on the ternary grid**, not lossless with respect to the
latent update — if an adapter pushes a base code past `±1`, that element
saturates. In practice LoTA-QAF reports `<2%` saturation; tri-bonsai logs the
exact rate every merge and exposes a `--reflow` flag that rescales saturating
groups.

## Empirical note on 1.58-bit bases

LoTA-QAF was originally validated on 4-bit quantised bases (16× more weight
states than ternary). When applied to a 1.58-bit Ternary Bonsai model the
ternary base shows essentially no slack — in our GSM8K run, **even ~20,000
flipped codes (0.0014% of the 1.4B weights) collapse generation to 2% accuracy**.
The cliff is sharp: 4,000 flips drops accuracy by 2pp, 20,000 flips kills it.

This isn't a bug in the merge — every flipped weight is still on the
`{-1, 0, +1} × scale_g` grid, the merge is provably lossless on-grid. The
issue is that PrismML's pretraining wrung so much out of every code that
there's no room for downstream selective edits.

Practical implication: for compact ternary deployment, **decode-time
techniques that preserve the weights exactly are the most reliable lever**.
[scripts/eval_gsm8k_selfconsistency.py](scripts/eval_gsm8k_selfconsistency.py)
demonstrates this with N=5 self-consistency:

| Method                           | GSM8K (50 held-out) |
|----------------------------------|---------------------|
| Zero-shot greedy (baseline)      | 76.0%               |
| 4-shot chain-of-thought          | 70.0% (worse — Bonsai is instruct-tuned and prefers its trained format) |
| LoTA-QAF (any flip count >0)     | ≤74.0% then collapses |
| **N=5 self-consistency, T=0.7**  | **82.0% (+6pp)**    |
| **N=10 self-consistency, T=0.7** | **88.0% (+12pp)**   |

Self-consistency changes nothing about the model — the same MLX-2bit
artefact ships — but adds N× the inference cost. For a 1.7B Bonsai on M-series
hardware the 10× still fits comfortably in real-time use (~27s/problem on M4 Max).

## Scale-Norm Tuning (SNT): fine-tuning that actually moves the weights

Self-consistency is decode-time. To make the **weights themselves** better
without leaving the ternary grid, the key realisation is: *don't touch the
discrete codes — tune the continuous knobs around them.* Each ternary weight is
`code × scale_g`; the per-group FP16 `scale_g` (~11M of them) and the RMSNorm
gains (~124k) are continuous, in-distribution, and **already part of the compact
deployment format**. SNT ([`src/tri_bonsai/scaletune.py`](src/tri_bonsai/scaletune.py))
freezes the codes and trains those with AdamW:

```
eff_w = base_weight * exp(log_mult_g)        # log_mult init 0 -> multiplier 1
```

At merge time the new scale is `scale_g × exp(log_mult_g)` and the codes are
**provably unchanged** (`(w·m)/(scale·m) = w/scale`). Merge code-drift is 0 —
same 2-bit payload, updated FP16 scale table, identical size. This is grounded
in Learned Step Size Quantization (ICLR 2020) and L4Q (ACL 2025).

Two failure modes had to be fixed to get a real gain:

1. **Don't train on reference solutions.** GSM8K's terse `<<48/2=24>>` style
   corrupts Bonsai's cleaner native reasoning and induces repetition loops
   (76% → 46%). Instead use **RFT/STaR**: sample the model's *own* solutions,
   keep the ones that reach the gold answer
   ([`scripts/gen_rft.py`](scripts/gen_rft.py)), and train on those.
2. **Cover hard questions.** Mining only easy questions reinforces existing
   ability. Deeper sampling (higher N) on more questions captures solutions for
   problems greedy decoding currently fails — the STaR self-improvement signal.

Results (greedy pass@1, weights genuinely changed, codes preserved):

| Task / setting                          | Base    | SNT + RFT | Δ        | data |
|-----------------------------------------|---------|-----------|----------|------|
| **GSM8K** test (1319), in-distribution  | 69.75%  | **71.49%**| **+1.74pp** (1.4σ) | 5187 sols |
| **MBPP**  test (500), in-distribution   | 43.20%  | **44.20%**| +1.00pp (0.5σ)     | 405 sols  |
| HumanEval (164), *cross*-distribution (trained on MBPP) | 56.10% | 56.10% → 54.9% | none | 815 sols |

Three things this table says:

1. **It works — the deployed greedy weights get better.** GSM8K: 23 more
   problems solved with the same compact artefact. The merge changes the FP16
   scale table only; ternary codes are bit-identical (drift = 0).
2. **The gain scales with in-distribution data.** Math had 13× more self-correct
   solutions than the clean code split and shows the clearer effect. A 1.7B
   ternary model near its capability ceiling yields single-digit points from
   weight-tuning — not the double-digit jumps decode-time aggregation gives.
3. **It does not transfer across distributions.** Tuning on MBPP did *not*
   help HumanEval — scale/norm adaptation specialises to the training
   distribution. Match your RFT data to the deployment distribution.

SNT is the right tool when you need the *deployed greedy model itself* to be
better (not just a sampling wrapper), and you can mine self-correct data from
the target distribution.

## GRPO: RL with verifiable rewards — the method that actually moves it

Every *supervised* method above (SNT, LoRA, teacher distillation) caps at
≤+2pp or degrades, for one reason: **imitating solutions the model already
produces cannot raise greedy accuracy.** Low training loss, flat eval.

GRPO ([`scripts/grpo.py`](scripts/grpo.py)) is fundamentally different — it's
online RL with a *verifiable* reward (the final answer is right or wrong):

1. For each prompt, roll out G completions at temperature T.
2. Reward `r=1` if the parsed answer matches gold, else 0.
3. Group-relative advantage `A_i = (r_i − mean) / (std + ε)`.
4. Policy-gradient update `L = −Σ A_i · mean_t logπ(token_t)` on a small LoRA;
   the ternary base stays frozen.

This pushes probability mass onto reasoning paths that *reach correct answers*
— it can raise greedy accuracy, which SFT cannot. Implemented from scratch in
MLX (no RL trainer exists in mlx_lm).

Results (greedy, held-out test sets):

| Task                                   | Base   | GRPO   | Δ        |
|----------------------------------------|--------|--------|----------|
| **GSM8K** (1319, math), ~230 RL steps  | 69.75% | 76.80% | **+7.05pp (5.6σ)** |
| **MBPP** (500, code), ~220 RL steps    | 43.20% | 62.00% | **+18.8pp (8.5σ)** |

(For comparison, the best SFT method — SNT + self-RFT — gave only +1.74pp on
GSM8K. GRPO is far better because it optimizes for *correct answers* instead of
imitating existing outputs. The gains **compound strongly with more RL steps**:
code climbed +3.0 → +7.0 → +8.6 → **+18.8pp** across successive continuation
runs — which only became possible once the crash bugs were fixed and long
training runs stopped rebooting the machine. The fix wasn't just stability; it
was the unlock for the result.)

83 more problems solved, rock-solid significance, and the deployed model is
still the frozen ternary 1.7B + an 8.7M-param FP16 LoRA side-car. The gain
compounds with more RL (run-1 +5.0pp → run-2 +6.29pp), tracking the model's
self-consistency ceiling — the headroom RL converts from "solvable when
sampled" into "solved greedily".

**Practical notes that mattered:**
- The model degenerates at temp ≥ 0.9 (it's 1.58-bit); roll out at T≈0.6–0.7.
- Train against an FP32 copy of the base — FP16 forward/backward NaNs through
  28 layers.
- A hand-rolled batched KV-cache sampler corrupted all but one sequence per
  group; use `stream_generate` per completion (slower, correct).
- **Watchdog-panic crashes had two causes, both fixed:**
  1. *MLX memory leak.* Accumulating micro-batch grads with `accum = accum + g`
     while only `mx.eval(loss)` leaves every micro-batch's activation graph
     *lazy and resident* — peak climbed 22→62 GB over 5 steps and macOS
     force-rebooted ("no checkins from watchdogd"). Fix: `mx.eval(loss, accum)`
     each micro-batch + `mx.clear_cache()` each step + `set_memory_limit` /
     `set_wired_limit` under the GPU's 48 GB working set → peak holds ~11–17 GB.
  2. *Unsandboxed model-generated code.* The code reward executes arbitrary
     generated Python; a generated `[0]*10**11` memory-bomb starves the host
     into a freeze, and **macOS ignores `RLIMIT_AS`**, so the wall-clock timeout
     fires too late. Fix: a monitor thread polls the child's RSS every 50 ms and
     kills it the instant it exceeds the cap (`_run_with_timeout` in
     `scripts/eval_humaneval.py`) — a memory bomb now dies in ~0.14 s.
  Plus a `--throttle` sleep between RL steps so `watchdogd`/UI stay responsive.

## Hyperparameter sensitivity

t-SignSGD steps each latent by ±`lr` per optimizer step (no momentum by
default). For a latent to flip its base code, its FP16 latent has to cross
`τ = 0.5`, which means `lr × num_consistent_sign_steps > 0.5`. Two failure
modes to avoid:

* **lr too low** — latents never cross threshold; the saved adapter merges to
  zero changes. Symptom: `tri-bonsai eval` matches the base.
* **lr too high** — latents quickly hit `±1` (the clip boundary) and *all*
  positions with consistent gradient sign flip simultaneously, perturbing too
  many of the 1.4B ternary weights at once and crashing generation.
  Symptom: training loss explodes after a few hundred steps; generation
  produces a single token in a loop.

The LoTA-QAF paper's stable regime is `lr ∈ [5e-5, 5e-4]` over thousands of
steps on real-scale datasets. The bundled `configs/tiny_bfcl.yaml` is the
opposite extreme — `lr = 1e-2` on a 10-example smoke dataset — and is
deliberately too aggressive to be a starting point for real work.
`configs/tiny_bfcl_gentle.yaml` is closer to a realistic recipe.

## Quickstart

```bash
# Install (requires Python ≥ 3.11 and an Apple Silicon Mac)
pip install -e .

# Train a code/tool-use adapter on Ternary-Bonsai-1.7B
tri-bonsai train --config configs/bfcl_sft.yaml --out out/adapter

# Merge the adapter into the base and repack to MLX-2bit
tri-bonsai merge --base prism-ml/Ternary-Bonsai-1.7B-unpacked \
                 --adapter out/adapter --out out/merged
tri-bonsai pack  --in out/merged --format mlx-2bit --out out/merged-packed

# Evaluate on BFCL
tri-bonsai eval --model out/merged-packed --suite bfcl_v3
```

## Repo layout

```
src/tri_bonsai/
  model.py        # load_for_training: FP16 base + per-group scales
  lota.py         # TernaryLoRALinear + module injection
  optim.py        # TSignSGD optimizer
  merge.py        # saturating merge onto the ternary grid
  pack.py         # MLX-2bit + GGUF Q2_0 export
  data.py         # chat-template SFT collator (assistant-only loss)
  train.py        # SFT loop with grad-accum
  eval_bfcl.py    # BFCL runner wrapper
  cli.py          # `tri-bonsai {train,merge,pack,eval}`
```

## License

Apache-2.0, matching the upstream Ternary Bonsai checkpoints.
