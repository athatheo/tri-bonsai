# We Taught a 1.58-Bit Model New Tricks: +18.8 Points on Code, on a MacBook

*How we fine-tuned PrismML's Ternary Bonsai 1.7B with from-scratch reinforcement learning in MLX — without touching a single ternary weight — and what six failed methods taught us along the way.*

---

## TL;DR

- **MBPP (code): 43.2% → 62.0% (+18.8pp, 8.5σ).** A double-digit jump on a held-out benchmark.
- **GSM8K (math): 69.75% → 76.8% (+7.05pp, 5.6σ)** — and we can show this is essentially the model's ceiling.
- The winning method is **GRPO — RL with verifiable rewards — implemented from scratch in MLX**, running entirely on one Apple M4 Max.
- The deployed model is **still the same compact 1.58-bit ternary network**. All 1.4B ternary codes are frozen and bit-identical; the only addition is an 8.7M-parameter LoRA side-car (~35 MB).
- Every supervised method we tried first — including distillation from a 5× larger teacher — capped at **+2pp or actively made the model worse**. The failure analysis is arguably more valuable than the result.
- Two kernel-panic-grade engineering bugs were silently capping every experiment. Fixing them didn't just stop the crashes — it **unlocked the compounding RL gains**.

All code, evals, and adapters are in the [tri-bonsai repo](../README.md).

---

## Why bother fine-tuning a ternary model?

Ternary models like [Ternary Bonsai](https://prismml.com/news/ternary-bonsai) store every weight as one of `{-1, 0, +1}` plus a shared FP16 scale per group of 128 — about **1.58 bits per weight**. The 1.7B variant fits in **0.37 GB** and runs at interactive speed on an iPhone. That's the promise: real intelligence, on-device, no cloud.

But there's a catch nobody talks about. **What happens when you want the model to be better at *your* task?** Quantization-aware fine-tuning literature (QLoRA, QA-LoRA, LoTA-QAF) is built around 4-bit bases. Nobody had publicly answered whether you can meaningfully fine-tune a 1.58-bit model *without destroying the very compactness that makes it interesting*.

Short answer: yes — but almost everything you'd try first doesn't work, and the reasons are instructive.

## The graveyard: six methods that failed (and why)

We ran every method against held-out GSM8K (math) and MBPP (code), greedy decoding, full test sets. Baselines: 69.75% and 43.2%.

| # | Method | Result | Cause of death |
|---|--------|--------|----------------|
| 1 | **LoTA-QAF** (flip ternary codes via ternary adapters) | collapses to ~0% | A 1.58-bit model has **zero weight redundancy**. Flipping even 20k of 1.4B codes (0.0014%) destroys generation. The codes *are* the intelligence. |
| 2 | **SFT on reference solutions** | 76% → 46% | GSM8K's terse `<<48/2=24>>` calculator style is *worse* than the model's native reasoning. Imitating it induces repetition loops. |
| 3 | **SNT + self-RFT** (tune the FP16 *scales*, train on the model's own correct solutions) | **+1.74pp** | The only SFT that helped. Scales are continuous and part of the deployment format — but 11M scale params can only *reweight* existing computation, not add capability. |
| 4 | **+ Embedding tuning** (29× more capacity) | worse | More freedom = faster drift off the pretrained optimum. Overfits ~5k examples instantly. |
| 5 | **Distillation from the 8B teacher** (5× larger, ~90% on GSM8K) | **−8pp** | The most counterintuitive result: a 1.7B can't *represent* the 8B's reasoning, so imitation just overwrites its own calibrated behavior. Val loss went down beautifully. Accuracy went down with it. |
| 6 | **LoRA + self-RFT** (real capacity, style-matched data) | flat | The smoking gun. Capacity wasn't the problem and style wasn't the problem. |

Line 6 is the finding that matters: **supervised fine-tuning on solutions the model already produces cannot raise its greedy accuracy.** Cross-entropy rewards *reproducing* outputs. It cannot teach a model to *prefer* its correct reasoning paths over its incorrect ones — and for a near-ceiling model, that preference is the entire game.

## The unlock: optimize for being right, not for sounding the same

If imitation can't work, optimize the thing you actually care about. Math answers and code have **verifiable rewards**: the answer matches or it doesn't; the tests pass or they don't. That's the setting for **GRPO** (group-relative policy optimization) — the technique behind the recent wave of RL-trained reasoning models.

MLX has no RL trainer, so we wrote one (~250 lines, [`scripts/grpo.py`](../scripts/grpo.py)):

1. For each prompt, sample G completions at temperature 0.7.
2. Reward `r = 1` if the parsed answer matches gold (math) or the generated function passes the test suite in a sandbox (code).
3. Group-relative advantage: `A_i = (r_i − mean) / (std + ε)` — a fully-solved or fully-failed prompt contributes zero gradient, for free.
4. Policy gradient on **only the LoRA side-car**; the ternary base never moves.

The deployment story survives intact: same 0.37 GB ternary network, same frozen codes (verified bit-identical), plus a 35 MB adapter.

### Results

| Benchmark (greedy, held-out) | Base | After GRPO | Δ |
|---|---|---|---|
| **MBPP code** (500 problems) | 43.2% | **62.0%** | **+18.8pp** (8.5σ) |
| **GSM8K math** (1319 problems) | 69.75% | **76.8%** | **+7.05pp** (5.6σ) |

For calibration: the best supervised method got +1.74pp on math. GRPO got 4× that on math and a *94-problem* improvement on code.

### The gains compound — if your machine survives long enough

The single most practical finding: GRPO gains on this model **compound across training continuations**. Code went +3.0 → +7.0 → +8.6 → **+18.8pp** over four successive crash-safe runs, each resumed from the previous best checkpoint.

We only discovered this because we fixed two bugs that were rebooting the machine mid-run — silently capping every experiment at "whatever you can learn in 90 minutes":

**Bug 1: a lazy-evaluation memory leak.** Accumulating gradients across micro-batches with `accum = accum + g` while only calling `mx.eval(loss)` leaves every micro-batch's *entire activation graph* lazy and resident. Peak memory climbed 22 → 62 GB over five steps, and macOS answered with a watchdog kernel panic. The fix is one line — `mx.eval(loss, accum)` — plus `mx.clear_cache()` per step. Peak memory: flat 14–18 GB forever after. If you train with gradient accumulation in MLX, check this today.

**Bug 2: model-generated code is adversarial by accident.** Our code reward executes arbitrary generated Python. A generated memory bomb will starve a Mac into a frozen state — and **macOS silently ignores `RLIMIT_AS`**, so the classic rlimit sandbox doesn't save you, and your wall-clock timeout can't fire because the parent process is frozen too. Our fix: a monitor thread polls the child's actual RSS every 50 ms and kills it at a hard cap. A memory bomb now dies in 0.14 seconds.

Zero panics since. Days of sustained RL on a laptop.

## The honest part: where the ceiling is

Math stopped at +7.05pp, and we can say *why* with some confidence. A model's RL-reachable ceiling is roughly its **sampling ceiling** — what it can do given many tries. For this 1.7B on GSM8K, that's ~78–80% on the full test set. RL closed the gap from 69.75% to 76.8%; the last couple of points are the asymptote, and further training visibly oscillates and degrades. **RL converts "can solve when sampling" into "solves greedily" — it cannot create capability that isn't there.**

Code had no such problem: a 43.2% baseline left enormous sampling headroom, which is exactly where the +18.8pp came from. If you're picking tasks to RL-tune a small model on, *measure the greedy-vs-sampling gap first*. It predicts your budget.

## Takeaways

1. **Never touch the codes.** In a 1.58-bit model, the ternary codes are saturated with information. Every method that edited them collapsed; every method that froze them survived.
2. **SFT cannot fix a near-ceiling model — RL can.** Imitation rewards reproduction; verifiable-reward RL rewards *correctness*. On the same model, same data sources, same hardware: +1.74pp vs +18.8pp.
3. **Distillation from a bigger teacher can hurt.** Falling val loss while accuracy falls is the tell.
4. **The greedy↔sampling gap is your RL budget.** Big gap (code): double-digit gains. Small gap (math): low single digits, then a wall.
5. **Stability engineering is not overhead — it's the experiment.** Both our crash bugs were invisible result-cappers. The +18.8pp only exists because long runs became possible.
6. **All of this runs on one MacBook.** From-scratch GRPO, a 1.7B policy, execution-sandboxed code rewards, full-benchmark evals — one M4 Max, MLX, no cluster.

## What's in the repo

- [`scripts/grpo.py`](../scripts/grpo.py) / [`grpo_code.py`](../scripts/grpo_code.py) — GRPO in MLX, with the memory-safety and trust-region machinery
- [`src/tri_bonsai/scaletune.py`](../src/tri_bonsai/scaletune.py) — Scale-Norm Tuning (the best *merge-free, fully ternary* method, +1.74pp)
- [`scripts/gen_rft.py`](../scripts/gen_rft.py) / [`gen_rft_code.py`](../scripts/gen_rft_code.py) — rejection-sampling data generation (gold-matched math, execution-filtered code)
- Hardened eval harnesses for GSM8K, MBPP, and HumanEval — including the RSS-killing sandbox
- The trained adapters: `out/grpo-code4/step-60` (+18.8pp) and `out/grpo-math5/step-10` (+7.05pp), loadable with stock `mlx_lm`

*Ternary models aren't frozen artifacts. They're a substrate — and with the right optimizer, they still have a lot to learn.*
