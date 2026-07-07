"""Merge a trained ternary adapter into the ternary base.

The merge is **lossless on the ternary grid**: every output weight is again
``code * scale_g`` with ``code in {-1, 0, +1}`` and the original per-group
``scale_g``. The only information that can be lost is when ``base_code +
delta_code`` exceeds ``±1`` and saturates back to the grid; we log the
saturation rate per layer and globally.

Optional rescaling (``reflow=True``) multiplies a group's ``scale_g`` by a
small factor whenever the saturation rate in that group exceeds a threshold;
this trades off byte-for-byte format identity for tighter merge fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn

from .lota import TAU, TernaryLoRALinear, _named_modules, broadcast_scale
from .model import GROUP_SIZE, codes_from_weight


@dataclass
class MergeReport:
    """Summary of a merge pass, suitable for logging or assertions in tests."""

    total_elements: int = 0
    saturated_elements: int = 0
    per_layer: dict[str, float] = field(default_factory=dict)

    @property
    def saturation_rate(self) -> float:
        return self.saturated_elements / max(self.total_elements, 1)


def _ternarize_hard(x: mx.array, tau: float = TAU) -> mx.array:
    """Final (non-STE) ternarisation used at merge time."""
    return (mx.sign(x) * (mx.abs(x) > tau).astype(x.dtype)).astype(mx.int8)


def _ternarize_top_k(x: mx.array, top_k_frac: float) -> mx.array:
    """Flip only the top ``top_k_frac`` of positions by ``|x|`` within this layer.

    Useful when the t-SignSGD run didn't have enough steps to push the top
    latents over a fixed ``τ`` threshold: instead of "flip if |x| > τ" we say
    "flip the ``top_k_frac`` most-consistently-signed positions in this layer".
    The sign of the flip still comes from ``sign(x)``.

    Ties at the cutoff value are broken by index (lower flat-index wins) so
    the resulting count is *exactly* ``k`` regardless of how many positions
    share the cutoff magnitude. The naive ``|x| >= cutoff`` mask blows up
    badly when t-SignSGD piles latents at the ``±(lr·steps)`` ceiling — many
    positions tie at the max and the mask captures all of them.
    """
    if top_k_frac <= 0:
        return mx.zeros_like(x).astype(mx.int8)
    abs_x = mx.abs(x)
    flat = mx.flatten(abs_x)
    n = int(flat.size)
    k = max(1, int(round(n * top_k_frac)))
    if k >= n:
        return mx.sign(x).astype(mx.int8)
    # Indices of the top-k by |x|. ``argsort`` is descending-cost but stable,
    # so positions that tie at the cutoff are picked in index order.
    order = mx.argsort(-flat)
    top_idx = order[:k]
    flat_mask = mx.zeros(n, dtype=x.dtype)
    flat_mask = mx.put_along_axis(
        flat_mask, top_idx, mx.ones((k,), dtype=x.dtype), axis=0
    )
    mask = flat_mask.reshape(x.shape)
    return (mx.sign(x) * mask).astype(mx.int8)


def merge_layer(
    layer: TernaryLoRALinear,
    *,
    reflow: bool = False,
    reflow_threshold: float = 0.05,
    reflow_factor: float = 1.5,
    tau: float = TAU,
    top_k_frac: float | None = None,
) -> tuple[nn.Linear, int, int]:
    """Merge one adapter; return ``(replacement_linear, saturated, total)``.

    ``replacement_linear`` is a fresh :class:`mlx.nn.Linear` whose weight lies
    on the ternary grid ``code * scale_g``. The original ``base`` linear is
    discarded.

    Two ternarisation modes:

    * ``top_k_frac=None`` (default) — fixed-τ thresholding ``|latent| > tau``.
      This is the canonical LoTA-QAF behaviour and produces meaningful flips
      when training reached enough optimizer steps that the top latents
      crossed ``tau``.
    * ``top_k_frac=<float in (0, 1)>`` — per-layer top-K%, flip the
      ``top_k_frac`` most-confident positions regardless of magnitude. Falls
      back gracefully when the run was too short for any latent to cross
      ``tau`` (the LoTA-QAF paper assumes ``lr × steps > 0.5``, which is easy
      to violate on first attempts).
    """
    base_codes = codes_from_weight(layer.base.weight, layer._scale, layer.group_size)
    if top_k_frac is not None:
        delta_codes = _ternarize_top_k(layer.delta_latent, top_k_frac)
    else:
        delta_codes = _ternarize_hard(layer.delta_latent, tau=tau)

    # Promote to int32 for the add: int8 arithmetic isn't universally supported
    # in MLX and the values fit easily.
    summed = base_codes.astype(mx.int32) + delta_codes.astype(mx.int32)
    new_codes = mx.clip(summed, -1, 1).astype(mx.int8)

    saturated_mask = summed != new_codes.astype(mx.int32)
    saturated = int(mx.sum(saturated_mask.astype(mx.int32)).item())
    total = int(new_codes.size)

    scale = layer._scale
    if reflow and total > 0:
        # Per-group saturation rate along the input axis.
        out_dim, in_dim = saturated_mask.shape
        g = layer.group_size
        per_group = mx.sum(
            saturated_mask.reshape(out_dim, in_dim // g, g).astype(mx.int32),
            axis=-1,
        ) / g
        bump = (per_group > reflow_threshold).astype(scale.dtype)
        # New scale; codes for saturating groups get a wider grid.
        scale = scale * (1.0 + bump * (reflow_factor - 1.0))

    # Rebuild the FP16 weight on the (possibly rescaled) grid.
    new_weight = new_codes.astype(layer.base.weight.dtype) * broadcast_scale(
        scale, layer.group_size
    )

    has_bias = "bias" in layer.base and layer.base.bias is not None
    replacement = nn.Linear(
        new_weight.shape[1], new_weight.shape[0], bias=has_bias
    )
    replacement.weight = new_weight
    if has_bias:
        replacement.bias = layer.base.bias
    return replacement, saturated, total


def merge_model(
    model: nn.Module,
    *,
    reflow: bool = False,
    reflow_threshold: float = 0.05,
    reflow_factor: float = 1.5,
    tau: float = TAU,
    top_k_frac: float | None = None,
) -> MergeReport:
    """Walk the model, merge every :class:`TernaryLoRALinear` in place.

    Mutates ``model`` so that downstream packing (:mod:`pack`) sees plain
    ``nn.Linear`` modules whose weights lie on the ternary grid.

    See :func:`merge_layer` for the meaning of ``tau`` and ``top_k_frac``.
    """
    report = MergeReport()

    # Collect first so we don't mutate during traversal.
    targets: list[tuple[str, str, nn.Module, TernaryLoRALinear]] = []
    for parent_name, parent in _named_modules(model):
        children = parent.children() if hasattr(parent, "children") else {}
        for child_name, child in children.items():
            if isinstance(child, TernaryLoRALinear):
                qname = f"{parent_name}.{child_name}" if parent_name else child_name
                targets.append((qname, child_name, parent, child))

    for qname, child_name, parent, layer in targets:
        replacement, saturated, total = merge_layer(
            layer,
            reflow=reflow,
            reflow_threshold=reflow_threshold,
            reflow_factor=reflow_factor,
            tau=tau,
            top_k_frac=top_k_frac,
        )
        setattr(parent, child_name, replacement)
        report.total_elements += total
        report.saturated_elements += saturated
        report.per_layer[qname] = saturated / max(total, 1)

    return report
