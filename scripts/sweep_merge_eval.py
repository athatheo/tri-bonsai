"""Sweep merge thresholds and evaluate on GSM8K.

For each (mode, threshold) pair this script reloads the base, re-injects
adapters, loads the trained adapter, merges with the chosen mode, then runs
the GSM8K eval. The base is freshly reloaded each iteration so an over-
aggressive merge in one iteration can't bleed into the next.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from tri_bonsai.lota import TernaryLoRALinear, _named_modules, inject_ternary_adapters
from tri_bonsai.merge import merge_model
from tri_bonsai.model import load_for_training

sys.path.insert(0, str(Path(__file__).parent))
from eval_gsm8k import SYSTEM, normalise, parse_answer  # noqa: E402


def run_one(
    base_dir: str,
    adapter_path: str,
    eval_jsonl: str,
    *,
    tau: float | None = None,
    top_k_frac: float | None = None,
    max_tokens: int = 384,
) -> tuple[float, float]:
    """Return (accuracy, saturation_rate)."""
    print(f"\n--- merge: tau={tau}  top_k_frac={top_k_frac} ---", flush=True)
    loaded = load_for_training(base_dir)
    inject_ternary_adapters(loaded.model, loaded.scales)
    adapter = mx.load(adapter_path)
    for name, module in _named_modules(loaded.model):
        if isinstance(module, TernaryLoRALinear):
            key = f"{name}.delta_latent" if name else "delta_latent"
            if key in adapter:
                module.delta_latent = adapter[key]
    kwargs = {}
    if top_k_frac is not None:
        kwargs["top_k_frac"] = top_k_frac
    elif tau is not None:
        kwargs["tau"] = tau
    report = merge_model(loaded.model, **kwargs)
    print(f"saturation rate: {report.saturation_rate:.4%}", flush=True)

    from mlx_lm import generate

    questions = [json.loads(line) for line in open(eval_jsonl)]
    correct = 0
    start = time.time()
    for i, q in enumerate(questions):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q["question"]},
        ]
        prompt = loaded.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        gen = generate(loaded.model, loaded.tokenizer, prompt=prompt,
                       max_tokens=max_tokens, verbose=False)
        pred = parse_answer(gen)
        gold = normalise(q["gold"])
        if pred == gold:
            correct += 1
    acc = correct / len(questions)
    elapsed = time.time() - start
    print(f"accuracy: {correct}/{len(questions)} = {acc:.2%}  ({elapsed:.1f}s)",
          flush=True)
    return acc, report.saturation_rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Ternary-Bonsai-1.7B-unpacked")
    ap.add_argument("--adapter", default="out/gsm8k-adapter/final/adapter.safetensors")
    ap.add_argument("--eval-jsonl", default="data/gsm8k_eval.jsonl")
    ap.add_argument("--out", default="out/sweep_results.json")
    args = ap.parse_args()

    sweeps: list[dict] = [
        # Sanity: zero flips should reproduce the 76% baseline exactly.
        {"top_k_frac": 0.0},
        # Genuinely tiny per-layer top-K, now that the tie-breaking bug is fixed.
        {"top_k_frac": 1e-6},   # ~1.4k flips total
        {"top_k_frac": 1e-5},   # ~14k flips total
        {"top_k_frac": 1e-4},   # ~140k flips total
        {"top_k_frac": 5e-4},   # ~700k flips total
    ]
    results = []
    for cfg in sweeps:
        try:
            acc, sat = run_one(args.base, args.adapter, args.eval_jsonl, **cfg)
            results.append({**cfg, "accuracy": acc, "saturation_rate": sat})
        except Exception as e:
            print(f"FAILED ({cfg}): {e}", flush=True)
            results.append({**cfg, "error": str(e)})

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    print("\n=== summary ===")
    for r in results:
        if "accuracy" in r:
            cfg_str = ", ".join(f"{k}={v}" for k, v in r.items()
                                if k not in ("accuracy", "saturation_rate"))
            print(f"  {cfg_str:35s} -> acc={r['accuracy']:.2%}  sat={r['saturation_rate']:.4%}")


if __name__ == "__main__":
    main()
