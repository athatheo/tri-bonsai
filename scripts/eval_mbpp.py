"""MBPP pass@1 (greedy) evaluation with execution, in-distribution for code SNT.

Mirrors the HumanEval harness but reads the MBPP-test eval JSONL built by the
filtering step (problem text + test_list + entry_point). Used to measure code
SNT *in-distribution* (train on MBPP train/val, test on MBPP test) — the fair
analog of the GSM8K math experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_humaneval import _extract_code, _run_with_timeout  # noqa: E402

CODER_SYSTEM = (
    "You are an expert Python programmer. Implement the requested function. "
    "Respond with ONE fenced ```python ... ``` block containing the complete "
    "function definition. No commentary outside the block."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-jsonl", default="data/mbpp_test_eval.jsonl")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--problems", type=int, default=None)
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter path")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = (load(args.model, adapter_path=args.adapter)
                  if args.adapter else load(args.model))
    sampler = make_sampler(temp=args.temp) if args.temp > 0 else None

    probs = [json.loads(l) for l in open(args.eval_jsonl)]
    if args.problems:
        probs = probs[: args.problems]

    passed = 0
    start = time.time()
    for i, p in enumerate(probs):
        user = (
            f"{p['text']}\n\nYour function must satisfy these tests:\n"
            + "\n".join(p["test_list"])
        )
        msgs = [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": user},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt)

        ok_any = False
        for _ in range(args.samples):
            parts = []
            for resp in stream_generate(model, tok, prompt_ids,
                                        max_tokens=args.max_tokens, sampler=sampler):
                parts.append(resp.text)
            code = _extract_code("".join(parts), p["entry_point"])
            program = (
                code + "\n" + (p.get("test_setup_code") or "") + "\n"
                + "\n".join(p["test_list"]) + "\n"
            )
            ok, _ = _run_with_timeout(program, 10.0)
            if ok:
                ok_any = True
                break
        passed += int(ok_any)
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(probs)}] running acc={passed/(i+1):.1%}", flush=True)

    acc = passed / len(probs)
    print(f"\n=== {args.model} (MBPP pass@1, N={args.samples}) ===")
    print(f"accuracy: {passed}/{len(probs)} = {acc:.2%}  ({time.time()-start:.0f}s)")
    if args.out:
        Path(args.out).write_text(json.dumps({"model": args.model, "accuracy": acc}))


if __name__ == "__main__":
    main()
