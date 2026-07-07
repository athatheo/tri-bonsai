"""Property tests for Scale-Norm Tuning (SNT).

SNT's whole value proposition rests on one invariant: tuning the per-group
multiplier and merging must leave the ternary **codes** unchanged (so the
deployment format is preserved). These tests verify that on synthetic ternary
weights, with no model download.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from tri_bonsai.model import GROUP_SIZE, codes_from_weight, recover_group_scales
from tri_bonsai.scaletune import ScaleTuneLinear, merge_scale_tuners


def _ternary_weight(out_dim: int, in_dim: int, seed: int = 0) -> mx.array:
    mx.random.seed(seed)
    codes = mx.clip(mx.round(mx.random.uniform(-1.5, 1.5, (out_dim, in_dim))), -1, 1)
    scales = mx.random.uniform(0.05, 0.25, (out_dim, in_dim // GROUP_SIZE))
    scale_full = mx.broadcast_to(
        scales[:, :, None], (out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)
    ).reshape(out_dim, in_dim)
    return (codes * scale_full).astype(mx.float16)


def test_init_is_identity() -> None:
    """log_mult=0 => multiplier 1 => wrapped layer matches the base exactly."""
    w = _ternary_weight(8, 256, seed=1)
    base = nn.Linear(256, 8, bias=False)
    base.weight = w
    layer = ScaleTuneLinear(base)
    x = mx.random.normal((4, 256)).astype(mx.float16)
    assert mx.allclose((x @ w.T).astype(mx.float32), layer(x).astype(mx.float32), atol=1e-3)


def test_merge_preserves_codes() -> None:
    """After tuning log_mult, the merged weight must have identical codes."""
    w = _ternary_weight(4, 256, seed=2)
    base = nn.Linear(256, 4, bias=False)
    base.weight = w
    layer = ScaleTuneLinear(base)
    # Apply a non-trivial per-group multiplier.
    layer.log_mult = mx.random.uniform(-0.3, 0.3, layer.log_mult.shape)

    old_codes = codes_from_weight(w, recover_group_scales(w))

    class Holder(nn.Module):
        pass

    parent = Holder()
    parent.q_proj = layer  # name must be in TERNARY_PROJ_NAMES
    report = merge_scale_tuners(parent)

    assert report["max_code_drift"] == 0
    new_w = parent.q_proj.weight
    new_codes = codes_from_weight(new_w, recover_group_scales(new_w))
    assert int(mx.sum((new_codes != old_codes).astype(mx.int32)).item()) == 0


def test_merge_scales_by_multiplier() -> None:
    """The merged scale should equal old_scale * exp(log_mult) per group."""
    w = _ternary_weight(2, 128, seed=3)
    base = nn.Linear(128, 2, bias=False)
    base.weight = w
    layer = ScaleTuneLinear(base)
    layer.log_mult = mx.full(layer.log_mult.shape, 0.1)  # uniform +10.5%

    old_scale = recover_group_scales(w)

    class Holder(nn.Module):
        pass

    parent = Holder()
    parent.gate_proj = layer
    merge_scale_tuners(parent)

    new_scale = recover_group_scales(parent.gate_proj.weight)
    expected = old_scale * mx.exp(mx.array(0.1))
    assert mx.allclose(new_scale.astype(mx.float32), expected.astype(mx.float32), rtol=0.02)
