"""Chat-template SFT collator with assistant-only loss masking.

The expected input is a JSONL file where every record contains a ``messages``
field in the standard OpenAI chat schema, e.g.

.. code-block:: json

    {"messages": [
        {"role": "system", "content": "You can call tools."},
        {"role": "user",   "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": "<tool_call>...</tool_call>"}
    ]}

For each example we render the conversation through the tokenizer's chat
template, then mark every token that did **not** come from an ``assistant``
turn with ``IGNORE_INDEX`` so the cross-entropy loss ignores it. This is the
standard SFT convention; the model learns to produce assistant outputs without
being penalised for the user-supplied context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mlx.core as mx

IGNORE_INDEX: int = -100


@dataclass
class Batch:
    """A padded training batch ready for the model."""

    input_ids: mx.array      # [B, T]
    labels: mx.array         # [B, T]; user/system positions are IGNORE_INDEX
    attention_mask: mx.array  # [B, T]; 1 where token is real, 0 where padding


def load_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def render_example(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Render one chat into ``(input_ids, labels)`` with assistant-only labels.

    We render each turn incrementally so we know which token offsets belong to
    the assistant. The ``apply_chat_template`` call is invoked twice per
    boundary: once with the assistant turn included, once without — the diff
    is exactly the assistant tokens.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    rendered = 0  # number of tokens already emitted

    for i, msg in enumerate(messages):
        prefix = tokenizer.apply_chat_template(
            messages[: i + 1],
            tokenize=True,
            add_generation_prompt=False,
        )
        new_tokens = prefix[rendered:]
        input_ids.extend(new_tokens)
        if msg["role"] == "assistant":
            labels.extend(new_tokens)
        else:
            labels.extend([IGNORE_INDEX] * len(new_tokens))
        rendered = len(prefix)

    return input_ids, labels


def iter_batches(
    records: list[dict],
    tokenizer,
    *,
    batch_size: int,
    max_seq_len: int,
    pad_id: int | None = None,
    shuffle_seed: int | None = None,
) -> Iterator[Batch]:
    """Yield padded training batches.

    Sequences longer than ``max_seq_len`` are truncated on the right (assistant
    text); for SFT this is the conventional choice — losing the tail of an
    answer is better than dropping the user prompt.
    """
    if pad_id is None:
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("tokenizer has no pad_token_id or eos_token_id")

    indices = list(range(len(records)))
    if shuffle_seed is not None:
        import random

        random.Random(shuffle_seed).shuffle(indices)

    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        encoded = [render_example(tokenizer, records[i]["messages"]) for i in chunk]
        encoded = [(ids[:max_seq_len], lbl[:max_seq_len]) for ids, lbl in encoded]
        max_len = max(len(ids) for ids, _ in encoded)
        ids_b = []
        lbl_b = []
        mask_b = []
        for ids, lbl in encoded:
            pad = max_len - len(ids)
            ids_b.append(ids + [pad_id] * pad)
            lbl_b.append(lbl + [IGNORE_INDEX] * pad)
            mask_b.append([1] * len(ids) + [0] * pad)
        yield Batch(
            input_ids=mx.array(ids_b, dtype=mx.int32),
            labels=mx.array(lbl_b, dtype=mx.int32),
            attention_mask=mx.array(mask_b, dtype=mx.int32),
        )
