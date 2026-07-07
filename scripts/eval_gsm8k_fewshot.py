"""Few-shot CoT evaluation on GSM8K, preserving the base model exactly.

LoTA-QAF can't drive a useful improvement on this 1.58-bit model — even tiny
numbers of code flips collapse the model because the ternary base has no
weight-level redundancy to absorb perturbation. So the "improve the model on
math/coding" goal needs an input-side lever: K-shot chain-of-thought prompting.

The K demonstrations are taken from the *train* split so they cannot leak the
held-out test problems. We pick them deterministically (seed 0) and render
them as previous user/assistant turns inside the chat template — exactly the
shape the model already knows from its instruct training.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_gsm8k import SYSTEM, normalise, parse_answer  # noqa: E402


def pick_shots(train_jsonl: Path, k: int, seed: int) -> list[dict]:
    """Pick ``k`` representative GSM8K demonstrations from the train split."""
    records = [json.loads(line) for line in open(train_jsonl)]
    # Bias toward medium-length problems (not trivial, not pathologically long).
    by_len = sorted(records, key=lambda r: len(r["messages"][1]["content"]))
    pool = by_len[len(by_len) // 4 : 3 * len(by_len) // 4]
    rng = random.Random(seed)
    return rng.sample(pool, k)


def build_messages(shots: list[dict], question: str) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": SYSTEM}]
    for shot in shots:
        # Each shot is the {messages: [system, user, assistant]} schema; we
        # take user+assistant only and append. The model already sees SYSTEM
        # at the top of the conversation.
        for m in shot["messages"]:
            if m["role"] != "system":
                msgs.append(m)
    msgs.append({"role": "user", "content": question})
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-jsonl", default="data/gsm8k_eval.jsonl")
    ap.add_argument("--train-jsonl", default="data/gsm8k_train.jsonl")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import generate, load

    print(f"Loading {args.model}...")
    model, tok = load(args.model)

    shots = pick_shots(Path(args.train_jsonl), args.shots, args.seed)
    print(f"Picked {len(shots)} shots from train split.")

    questions = [json.loads(line) for line in open(args.eval_jsonl)]
    correct = 0
    rows = []
    start = time.time()
    for i, q in enumerate(questions):
        msgs = build_messages(shots, q["question"])
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        gen = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, verbose=False)
        pred = parse_answer(gen)
        gold = normalise(q["gold"])
        ok = pred == gold
        correct += int(ok)
        rows.append({"i": i, "gold": gold, "pred": pred, "ok": ok})
        flag = "OK" if ok else "  "
        print(f"  [{i+1:3d}/{len(questions)}] {flag} gold={gold!s:>8s} pred={pred!s:>10s}",
              flush=True)

    acc = correct / len(questions)
    elapsed = time.time() - start
    print(f"\n=== {args.model}  ({args.shots}-shot) ===")
    print(f"accuracy: {correct}/{len(questions)} = {acc:.2%}")
    print(f"elapsed:  {elapsed:.1f}s")

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "model": args.model,
                    "shots": args.shots,
                    "seed": args.seed,
                    "accuracy": acc,
                    "rows": rows,
                },
                indent=2,
            )
        )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
