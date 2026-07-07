"""Load a Ternary Bonsai checkpoint for training and recover per-group FP16 scales.

We train against the **unpacked** FP16 view of the model (e.g.
`prism-ml/Ternary-Bonsai-1.7B-unpacked`). Each ternary projection's stored FP16
weights satisfy ``w = code * scale_g`` where ``code in {-1, 0, +1}`` and
``scale_g`` is shared across each contiguous block of ``GROUP_SIZE`` elements
along the input axis. We recover ``scale_g`` per row-group as the absolute max,
which matches PrismML's packing convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn

GROUP_SIZE = 128

# Projection short-names we attach adapters to. These mirror the Qwen3 attention
# and SwiGLU MLP layout described in the Ternary-Bonsai model card.
TERNARY_PROJ_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LoadedModel:
    """Bundle returned by :func:`load_for_training`.

    ``scales`` maps each ternary projection's fully-qualified name (e.g.
    ``model.layers.0.self_attn.q_proj``) to an array of shape
    ``[out_features, in_features // GROUP_SIZE]``.
    """

    model: nn.Module
    tokenizer: object
    scales: dict[str, mx.array]


def iter_ternary_linears(model: nn.Module) -> Iterator[tuple[str, nn.Linear]]:
    """Yield ``(qualified_name, module)`` for every ternary projection."""
    for name, module in _named_modules(model):
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in TERNARY_PROJ_NAMES:
            yield name, module


def recover_group_scales(weight: mx.array, group_size: int = GROUP_SIZE) -> mx.array:
    """Recover per-row-group FP16 scales from an FP16 ternary weight matrix.

    The packing convention is contiguous groups of ``group_size`` along the
    input axis (axis ``-1``). For each group, the scale is ``max(|w|)``; for
    all-zero groups the scale is set to ``1`` (the value is unused at inference
    because every code in the group is zero).
    """
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"input dim {weight.shape[-1]} not divisible by group size {group_size}"
        )
    out_dim, in_dim = weight.shape
    grouped = weight.reshape(out_dim, in_dim // group_size, group_size)
    scales = mx.max(mx.abs(grouped), axis=-1)
    # Avoid zero scales (would break the codes = w / scale division downstream).
    scales = mx.where(scales == 0, mx.ones_like(scales), scales)
    return scales.astype(weight.dtype)


def codes_from_weight(
    weight: mx.array, scales: mx.array, group_size: int = GROUP_SIZE
) -> mx.array:
    """Recover ternary codes in ``{-1, 0, +1}`` from FP16 weight + scales."""
    out_dim, in_dim = weight.shape
    expanded = scales[..., None].reshape(out_dim, in_dim // group_size, 1)
    grouped = weight.reshape(out_dim, in_dim // group_size, group_size)
    return mx.round(grouped / expanded).astype(mx.int8).reshape(out_dim, in_dim)


def load_for_training(
    repo_or_path: str,
    *,
    group_size: int = GROUP_SIZE,
) -> LoadedModel:
    """Load Ternary Bonsai unpacked FP16 weights + recover per-group scales.

    Parameters
    ----------
    repo_or_path
        Hugging Face repo id (e.g. ``prism-ml/Ternary-Bonsai-1.7B-unpacked``)
        or a local directory containing the unpacked safetensors.
    group_size
        Group size for scale recovery; must match the packing convention.
    """
    # Imported lazily so the rest of the package can be imported without MLX
    # being initialized (useful for unit-testing pure-Python helpers).
    from mlx_lm.utils import load as _load

    model, tokenizer = _load(repo_or_path)

    scales: dict[str, mx.array] = {}
    for name, linear in iter_ternary_linears(model):
        scales[name] = recover_group_scales(linear.weight, group_size)

    return LoadedModel(model=model, tokenizer=tokenizer, scales=scales)


def _named_modules(
    module: nn.Module, prefix: str = ""
) -> Iterator[tuple[str, nn.Module]]:
    """MLX equivalent of ``torch.nn.Module.named_modules``.

    MLX ships :py:meth:`nn.Module.named_modules` on recent versions; this
    wrapper exists so the rest of the codebase doesn't have to guard against
    version skew.
    """
    yield prefix, module
    children = getattr(module, "children", None)
    if children is None:
        return
    for child_name, child in module.children().items():
        child_prefix = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, list):
            for i, item in enumerate(child):
                if isinstance(item, nn.Module):
                    yield from _named_modules(item, f"{child_prefix}.{i}")
        elif isinstance(child, nn.Module):
            yield from _named_modules(child, child_prefix)
