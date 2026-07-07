"""Convert GSM8K into the chat-template JSONL that tri-bonsai's SFT loop wants.

GSM8K (Cobbe et al., 2021) is 7.5k math word problems with chain-of-thought
solutions. Each example looks like::

    question: Natalia sold clips to 48 of her friends ...
    answer:   Natalia sold 48/2 = <<48/2=24>>24 clips in May. ... #### 72

We render this as a single user→assistant turn. The assistant turn keeps the
``<<a/b=c>>`` calculator scratchpad (Bonsai already knows that idiom) and the
``#### N`` final-answer marker (easy to parse at eval time).

We split off 50 problems from the *test* set as held-out evaluation. The train
JSONL contains the entire 7.5k training set.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

SYSTEM = (
    "You are a careful math tutor. Solve each problem step by step, "
    "showing the arithmetic, and end your answer with `#### N` where N is "
    "the final numeric answer."
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def to_message(ex: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ex["question"].strip()},
            {"role": "assistant", "content": ex["answer"].strip()},
        ]
    }


def main() -> None:
    print("Loading openai/gsm8k...")
    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")
    print(f"  train: {len(train)}   test: {len(test)}")

    # Train set -> full chat JSONL.
    train_path = DATA_DIR / "gsm8k_train.jsonl"
    with train_path.open("w") as f:
        for ex in train:
            f.write(json.dumps(to_message(ex)) + "\n")
    print(f"wrote {train_path}: {len(train)} examples")

    # Eval set -> 50 held-out problems (question + gold final answer only).
    rng = random.Random(0)
    eval_idx = rng.sample(range(len(test)), 50)
    eval_path = DATA_DIR / "gsm8k_eval.jsonl"
    with eval_path.open("w") as f:
        for i in eval_idx:
            ex = test[i]
            # Strip the gold rationale so we can score the model's own work;
            # keep just the final "#### N" number for grading.
            gold = ex["answer"].rsplit("####", 1)[-1].strip()
            f.write(
                json.dumps(
                    {
                        "question": ex["question"].strip(),
                        "gold": gold,
                    }
                )
                + "\n"
            )
    print(f"wrote {eval_path}: 50 held-out problems")


if __name__ == "__main__":
    main()
