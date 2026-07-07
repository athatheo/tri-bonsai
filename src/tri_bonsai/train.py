"""SFT training loop for ternary LoRA adapters.

The loop is deliberately small — it mirrors the structure of
``mlx_lm/tuner/trainer.py`` so anyone who has fine-tuned with stock mlx-lm can
read it at a glance. The only deviations:

* Only ``delta_latent`` parameters are trainable. The freezing happens in
  :func:`lota.inject_ternary_adapters`, so this loop trusts MLX's
  ``trainable_parameters()`` and never filters the gradient tree by hand.
* The optimizer is :class:`TSignSGD`; no float momentum state grows with model size.
* We save just the trained ``delta_latent`` tensors (not the full model) until
  :mod:`merge` is run.

Gradient accumulation is implemented in the dumb-and-obvious way (sum grads
across micro-batches, divide before stepping) because on a 16 GB Mac with
1.7B FP16 the activation budget already dominates.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from .data import IGNORE_INDEX, Batch, iter_batches, load_jsonl
from .lota import TernaryLoRALinear, inject_ternary_adapters
from .model import load_for_training
from .optim import TSignSGD


@dataclass
class TrainConfig:
    base_model: str
    train_jsonl: str
    out_dir: str
    epochs: int = 2
    micro_batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 2048
    learning_rate: float = 1e-3
    log_every: int = 10
    save_every: int = 200
    seed: int = 0
    max_steps: int | None = None


def loss_fn(model: nn.Module, batch: Batch) -> mx.array:
    """Token-averaged cross-entropy over assistant positions only."""
    logits = model(batch.input_ids)
    # Standard next-token shift: predict position t+1 from inputs up to t.
    logits = logits[:, :-1, :].astype(mx.float32)
    targets = batch.labels[:, 1:]
    valid = targets != IGNORE_INDEX
    # Replace ignored positions with 0 so cross_entropy doesn't see negatives;
    # we'll mask them out in the reduction.
    safe_targets = mx.where(valid, targets, mx.zeros_like(targets))
    per_token = nn.losses.cross_entropy(logits, safe_targets, reduction="none")
    per_token = per_token * valid.astype(per_token.dtype)
    denom = mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)
    return mx.sum(per_token) / denom


def save_adapter(model: nn.Module, out_dir: Path) -> None:
    """Write only the trained ``delta_latent`` tensors plus a manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, mx.array] = {}
    layers: list[str] = []
    for name, module in _walk(model):
        if isinstance(module, TernaryLoRALinear):
            payload[f"{name}.delta_latent"] = module.delta_latent
            payload[f"{name}.scale"] = module._scale
            layers.append(name)
    mx.save_safetensors(str(out_dir / "adapter.safetensors"), payload)
    (out_dir / "adapter.json").write_text(
        json.dumps(
            {"method": "lota-qaf", "group_size": 128, "layers": layers},
            indent=2,
        )
    )


def train(cfg: TrainConfig) -> None:
    """Run SFT with the supplied :class:`TrainConfig`."""
    loaded = load_for_training(cfg.base_model)
    wrapped = inject_ternary_adapters(loaded.model, loaded.scales)
    if not wrapped:
        raise RuntimeError(
            "no ternary projections were wrapped — check TERNARY_PROJ_NAMES "
            "against the loaded model's module names"
        )

    records = load_jsonl(cfg.train_jsonl)
    optimizer = TSignSGD(learning_rate=cfg.learning_rate)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_and_grad = nn.value_and_grad(loaded.model, loss_fn)

    step = 0
    accum_grads = None
    start = time.time()
    for epoch in range(cfg.epochs):
        for batch in iter_batches(
            records,
            loaded.tokenizer,
            batch_size=cfg.micro_batch_size,
            max_seq_len=cfg.max_seq_len,
            shuffle_seed=cfg.seed + epoch,
        ):
            loss, grads = loss_and_grad(loaded.model, batch)
            mx.eval(loss)

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

            if (step + 1) % cfg.grad_accum == 0:
                averaged = tree_map(lambda g: g / cfg.grad_accum, accum_grads)
                optimizer.update(loaded.model, averaged)
                mx.eval(loaded.model.parameters(), optimizer.state)
                accum_grads = None

            if step % cfg.log_every == 0:
                elapsed = time.time() - start
                print(
                    f"epoch={epoch} step={step} loss={loss.item():.4f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if step > 0 and step % cfg.save_every == 0:
                save_adapter(loaded.model, out_dir / f"step-{step}")

            step += 1
            if cfg.max_steps is not None and step >= cfg.max_steps:
                save_adapter(loaded.model, out_dir / "final")
                return

    save_adapter(loaded.model, out_dir / "final")


def _walk(module: nn.Module, prefix: str = ""):
    yield prefix, module
    children = module.children() if hasattr(module, "children") else {}
    for child_name, child in children.items():
        sub = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, list):
            for i, item in enumerate(child):
                if isinstance(item, nn.Module):
                    yield from _walk(item, f"{sub}.{i}")
        elif isinstance(child, nn.Module):
            yield from _walk(child, sub)
