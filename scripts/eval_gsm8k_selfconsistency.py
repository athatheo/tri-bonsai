"""Self-consistency GSM8K eval.

For each question, sample N reasoning chains at temperature T, parse the
final number from each, return the majority-vote answer. Self-consistency
(Wang et al., 2022) is a deployment-time technique that reliably adds 5-10pp
on math benchmarks and changes **nothing** about the model — the same
1.58-bit ternary weights ship, we just sample at decode time.

This is the cleanest "improve math without breaking the ternary property"
lever available, given that even tiny code flips collapse this model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_gsm8k import SYSTEM, normalise, parse_answer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-jsonl", default="data/gsm8k_eval.jsonl")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.generate import stream_generate

    print(f"Loading {args.model}...")
    model, tok = load(args.model)

    sampler = make_sampler(temp=args.temp)

    questions = [json.loads(line) for line in open(args.eval_jsonl)]
    correct = 0
    rows = []
    start = time.time()
    for i, q in enumerate(questions):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q["question"]},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt)

        votes: list[str] = []
        chains: list[str] = []
        for _ in range(args.samples):
            text_parts = []
            for resp in stream_generate(
                model, tok, prompt_ids, max_tokens=args.max_tokens, sampler=sampler
            ):
                text_parts.append(resp.text)
            gen = "".join(text_parts)
            chains.append(gen)
            pred = parse_answer(gen)
            if pred is not None:
                votes.append(pred)

        if votes:
            winner, _ = Counter(votes).most_common(1)[0]
        else:
            winner = None
        gold = normalise(q["gold"])
        ok = winner == gold
        correct += int(ok)
        rows.append({"i": i, "gold": gold, "pred": winner, "ok": ok, "votes": votes})
        flag = "OK" if ok else "  "
        vote_str = ",".join(votes[:args.samples])
        print(f"  [{i+1:3d}/{len(questions)}] {flag} gold={gold!s:>8s} "
              f"win={winner!s:>8s}  votes=[{vote_str}]", flush=True)

    acc = correct / len(questions)
    elapsed = time.time() - start
    print(f"\n=== {args.model}  (N={args.samples} self-consistency, T={args.temp}) ===")
    print(f"accuracy: {correct}/{len(questions)} = {acc:.2%}")
    print(f"elapsed:  {elapsed:.1f}s")

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "model": args.model,
                    "samples": args.samples,
                    "temp": args.temp,
                    "accuracy": acc,
                    "rows": rows,
                },
                indent=2,
            )
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
