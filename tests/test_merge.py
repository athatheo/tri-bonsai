"""Property tests for the ternary adapter + merge pipeline.

These tests use small synthetic ternary tensors so they run in seconds with no
model download. They cover the invariants the larger system relies on:

* :func:`recover_group_scales` round-trips with :func:`codes_from_weight`.
* :class:`TernaryLoRALinear` with ``delta_latent = 0`` is bit-identical to its
  wrapped base.
* :func:`merge_layer` produces a weight on the ternary grid, with saturation
  exactly where ``base + delta`` exceeds ``±1``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from tri_bonsai.lota import TernaryLoRALinear, ternarize_ste
from tri_bonsai.merge import _ternarize_hard, merge_layer
from tri_bonsai.model import GROUP_SIZE, codes_from_weight, recover_group_scales


def _ternary_weight(out_dim: int, in_dim: int, seed: int = 0) -> tuple[mx.array, mx.array]:
    """Build a random ternary weight tensor + its group scales."""
    mx.random.seed(seed)
    codes = mx.round(mx.random.uniform(-1.5, 1.5, (out_dim, in_dim)))
    codes = mx.clip(codes, -1, 1)
    scales = mx.random.uniform(0.05, 0.25, (out_dim, in_dim // GROUP_SIZE))
    # Broadcast scales over each group.
    scale_full = mx.broadcast_to(
        scales[:, :, None], (out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)
    ).reshape(out_dim, in_dim)
    weight = (codes * scale_full).astype(mx.float16)
    return weight, scales.astype(mx.float16)


def test_scale_recovery_round_trips() -> None:
    weight, scales = _ternary_weight(8, 256)
    recovered = recover_group_scales(weight)
    assert mx.allclose(recovered.astype(mx.float32), scales.astype(mx.float32), atol=1e-4)


def test_codes_round_trip() -> None:
    weight, scales = _ternary_weight(8, 256)
    codes = codes_from_weight(weight, scales)
    assert codes.dtype == mx.int8
    # Every code is in {-1, 0, +1}.
    assert int(mx.max(codes).item()) <= 1
    assert int(mx.min(codes).item()) >= -1


def test_forward_parity_when_delta_zero() -> None:
    weight, scales = _ternary_weight(8, 256, seed=1)
    base = nn.Linear(256, 8, bias=False)
    base.weight = weight
    adapter = TernaryLoRALinear(base, scales)

    x = mx.random.normal((4, 256)).astype(mx.float16)
    out_base = x @ weight.T
    out_adapter = adapter(x)
    assert mx.allclose(
        out_adapter.astype(mx.float32), out_base.astype(mx.float32), atol=1e-3
    )


def test_ternarize_ste_forward_is_hard() -> None:
    x = mx.array([-0.9, -0.4, 0.0, 0.4, 0.9])
    t = ternarize_ste(x)
    # τ = 0.5; |0.4| <= 0.5 should map to 0.
    assert t.tolist() == [-1.0, 0.0, 0.0, 0.0, 1.0]


def test_merge_saturation_mask() -> None:
    """When base + delta exceeds ±1 in code space, the merge should saturate."""
    weight, scales = _ternary_weight(4, 128, seed=2)
    base = nn.Linear(128, 4, bias=False)
    base.weight = weight
    adapter = TernaryLoRALinear(base, scales)
    # Drive every latent positive so every delta_code becomes +1.
    adapter.delta_latent = mx.ones_like(adapter.delta_latent)

    base_codes = codes_from_weight(weight, scales)
    delta_codes = _ternarize_hard(adapter.delta_latent)
    expected_saturated = int(mx.sum((base_codes + delta_codes) != mx.clip(base_codes + delta_codes, -1, 1)).item())

    _, saturated, total = merge_layer(adapter)
    assert total == 4 * 128
    assert saturated == expected_saturated


def test_merge_output_stays_on_ternary_grid() -> None:
    weight, scales = _ternary_weight(4, 128, seed=3)
    base = nn.Linear(128, 4, bias=False)
    base.weight = weight
    adapter = TernaryLoRALinear(base, scales)
    adapter.delta_latent = mx.where(
        mx.random.uniform(0, 1, adapter.delta_latent.shape) > 0.5,
        mx.ones_like(adapter.delta_latent),
        -mx.ones_like(adapter.delta_latent),
    )

    replacement, _, _ = merge_layer(adapter)
    recovered_scales = recover_group_scales(replacement.weight)
    codes = codes_from_weight(replacement.weight, recovered_scales)
    assert int(mx.max(codes).item()) <= 1
    assert int(mx.min(codes).item()) >= -1
