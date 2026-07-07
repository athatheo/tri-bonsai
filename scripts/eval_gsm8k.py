"""Score a Bonsai/Ternary-Bonsai model on the held-out GSM8K eval set.

We feed each question through the model's chat template (system prompt from
``prep_gsm8k.py``) and parse the final number out of the generated answer.
Three parse strategies, in order of preference:

1. last ``#### N`` marker (the format we trained on),
2. last "the answer is N" / "= N" anchor,
3. last bare number in the output.

Numbers are normalised by stripping commas and trailing ``.`` / ``$`` etc.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


SYSTEM = (
    "You are a careful math tutor. Solve each problem step by step, "
    "showing the arithmetic, and end your answer with `#### N` where N is "
    "the final numeric answer."
)


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalise(num_str: str) -> str:
    s = num_str.replace(",", "").rstrip(".$%").strip()
    try:
        # Compare as floats to be robust to "72" vs "72.0".
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def parse_answer(text: str) -> str | None:
    # 1) explicit #### marker
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return normalise(m.group(0))
    # 2) "the answer is N" / "= N" at the end
    for anchor_re in (r"answer is\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
                      r"=\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\.?$"):
        m = re.search(anchor_re, text.lower())
        if m:
            return normalise(m.group(1))
    # 3) bare last number anywhere
    matches = _NUM_RE.findall(text)
    if matches:
        return normalise(matches[-1])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local model dir")
    ap.add_argument("--eval-jsonl", default="data/gsm8k_eval.jsonl")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter path")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import generate, load

    print(f"Loading {args.model}" + (f" + adapter {args.adapter}" if args.adapter else ""))
    model, tok = load(args.model, adapter_path=args.adapter) if args.adapter else load(args.model)

    questions = [json.loads(line) for line in open(args.eval_jsonl)]
    print(f"Eval set: {len(questions)} problems")

    correct = 0
    rows = []
    start = time.time()
    for i, q in enumerate(questions):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q["question"]},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        gen = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, verbose=False)
        pred = parse_answer(gen)
        gold = normalise(q["gold"])
        ok = (pred == gold)
        correct += int(ok)
        rows.append({"i": i, "gold": gold, "pred": pred, "ok": ok, "gen": gen})
        flag = "OK" if ok else "  "
        print(f"  [{i+1:3d}/{len(questions)}] {flag} gold={gold!s:>8s} pred={pred!s:>10s}",
              flush=True)

    acc = correct / len(questions)
    elapsed = time.time() - start
    print(f"\n=== {args.model} ===")
    print(f"accuracy: {correct}/{len(questions)} = {acc:.2%}")
    print(f"elapsed:  {elapsed:.1f}s ({elapsed/len(questions):.1f}s/problem)")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"model": args.model, "accuracy": acc, "rows": rows}, indent=2)
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
