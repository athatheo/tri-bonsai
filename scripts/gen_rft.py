"""Generate a Rejection-sampling Fine-Tuning (RFT / STaR) dataset.

Training Bonsai on GSM8K's *reference* solutions degrades it: the references
are terse ``<<48/2=24>>`` calculator-style, and imitating them corrupts the
model's cleaner native reasoning and induces repetition loops (76% -> 46%).

RFT fixes this by training on the model's **own correct** solutions:

1. For each train question, sample K chains at temperature T.
2. Keep a chain only if it (a) parses to the gold final answer and (b) passes a
   repetition / length sanity filter.
3. Write the kept chains as ``{system, user=question, assistant=self_solution}``.

The result reinforces correct reasoning in the model's native voice — exactly
the chains that already make self-consistency work — so baking them into the
weights should lift greedy pass@1 without the style-corruption collapse.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_gsm8k import SYSTEM, normalise, parse_answer  # noqa: E402


def looks_degenerate(text: str) -> bool:
    """Reject obvious repetition loops and pathological outputs."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True
    # Any single non-trivial line repeated 3+ times => loop.
    from collections import Counter

    counts = Counter(ln for ln in lines if len(ln) > 15)
    if counts and max(counts.values()) >= 3:
        return True
    # Excessively long (the model rambling) — GSM8K solutions are short.
    if len(text) > 2000:
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Ternary-Bonsai-1.7B-unpacked")
    ap.add_argument("--train-jsonl", default="data/gsm8k_train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N train Qs")
    ap.add_argument("--questions", type=int, default=1000, help="how many train Qs to mine")
    ap.add_argument("--samples", type=int, default=4, help="chains per question")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-per-question", type=int, default=2, help="cap kept chains/Q")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    print(f"Loading {args.model}...")
    model, tok = load(args.model)
    sampler = make_sampler(temp=args.temp)

    all_records = [json.loads(l) for l in open(args.train_jsonl)]
    records = all_records[args.offset : args.offset + args.questions]
    print(f"mining {len(records)} questions (offset {args.offset}) x {args.samples} samples")

    kept = 0
    n_q_with_kept = 0
    out_f = open(args.out, "w")
    start = time.time()
    for i, rec in enumerate(records):
        question = rec["messages"][1]["content"]
        gold = normalise(rec["messages"][2]["content"].rsplit("####", 1)[-1].strip())

        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt)

        kept_this_q = 0
        seen_solutions = set()
        for _ in range(args.samples):
            parts = []
            for resp in stream_generate(
                model, tok, prompt_ids, max_tokens=args.max_tokens, sampler=sampler
            ):
                parts.append(resp.text)
            sol = "".join(parts).strip()
            if looks_degenerate(sol):
                continue
            if parse_answer(sol) != gold:
                continue
            # Dedup near-identical solutions for the same question.
            sig = sol[:80]
            if sig in seen_solutions:
                continue
            seen_solutions.add(sig)
            out_f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": sol},
                ]
            }) + "\n")
            out_f.flush()
            kept += 1
            kept_this_q += 1
            if kept_this_q >= args.max_per_question:
                break
        if kept_this_q:
            n_q_with_kept += 1
        if (i + 1) % 25 == 0:
            el = time.time() - start
            rate = (i + 1) / el
            eta = (len(records) - i - 1) / rate
            print(f"  [{i+1}/{len(records)}] kept={kept} "
                  f"(from {n_q_with_kept} Qs)  {el:.0f}s  eta={eta:.0f}s", flush=True)

    out_f.close()
    print(f"\nwrote {kept} self-correct solutions from {n_q_with_kept} questions -> {args.out}")


if __name__ == "__main__":
    main()
