"""Generate a code RFT/STaR dataset from MBPP with execution filtering.

Same idea as gen_rft.py but for code: sample the model's own solutions to MBPP
problems, **run them against the problem's test_list in a sandbox**, and keep
only the ones that pass. Training on these self-correct, native-style solutions
(rather than reference code) is what made the math SNT run work.

Eval is on HumanEval, which is disjoint from MBPP, so this is a clean
train/test split.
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


def passes_tests(completion: str, entry_point: str, test_list: list[str],
                 setup: str, timeout_s: float = 10.0) -> bool:
    code = _extract_code(completion, entry_point)
    program = code + "\n" + (setup or "") + "\n" + "\n".join(test_list) + "\n"
    ok, _ = _run_with_timeout(program, timeout_s)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Ternary-Bonsai-1.7B-unpacked")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-per-question", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None, help="cap problems (smoke test)")
    args = ap.parse_args()

    from datasets import load_dataset
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    print(f"Loading {args.model}...")
    model, tok = load(args.model)
    sampler = make_sampler(temp=args.temp)

    # MBPP "full" config: 974 problems, disjoint from HumanEval.
    ds = load_dataset("mbpp", "full", split="train+validation+test+prompt")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"MBPP problems: {len(ds)}")

    kept = 0
    n_solved = 0
    out_f = open(args.out, "w")
    start = time.time()
    for i, prob in enumerate(ds):
        # Derive the function name from the first test assertion.
        tests = prob["test_list"]
        entry = "solution"
        for t in tests:
            # e.g. "assert similar_elements((3,4),(5,4))==(4,)" -> similar_elements
            import re
            m = re.search(r"assert\s+([a-zA-Z_]\w*)\s*\(", t)
            if m:
                entry = m.group(1)
                break

        user = (
            f"{prob['text'].strip()}\n\n"
            f"Your function must satisfy these tests:\n"
            + "\n".join(tests)
        )
        msgs = [
            {"role": "system", "content": CODER_SYSTEM},
            {"role": "user", "content": user},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt)

        kept_this = 0
        seen = set()
        for _ in range(args.samples):
            parts = []
            for resp in stream_generate(model, tok, prompt_ids,
                                        max_tokens=args.max_tokens, sampler=sampler):
                parts.append(resp.text)
            sol = "".join(parts).strip()
            if not passes_tests(sol, entry, tests, prob.get("test_setup_code", "")):
                continue
            sig = sol[:80]
            if sig in seen:
                continue
            seen.add(sig)
            out_f.write(json.dumps({"messages": [
                {"role": "system", "content": CODER_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": sol},
            ]}) + "\n")
            out_f.flush()
            kept += 1
            kept_this += 1
            if kept_this >= args.max_per_question:
                break
        if kept_this:
            n_solved += 1
        if (i + 1) % 25 == 0:
            el = time.time() - start
            eta = (len(ds) - i - 1) / ((i + 1) / el)
            print(f"  [{i+1}/{len(ds)}] kept={kept} (solved {n_solved})  "
                  f"{el:.0f}s eta={eta:.0f}s", flush=True)

    out_f.close()
    print(f"\nwrote {kept} self-correct code solutions from {n_solved} problems -> {args.out}")


if __name__ == "__main__":
    main()
