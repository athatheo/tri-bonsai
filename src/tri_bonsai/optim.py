"""Ternary Signed Gradient Descent (t-SignSGD), the LoTA-QAF optimizer.

The optimizer is intentionally minimal: each step it pushes the latent in the
direction opposite the gradient by a fixed-magnitude step (``learning_rate``),
then clips back to ``[-1, 1]``. Because only the sign of the gradient is used,
the latent itself never accumulates information that the merge step can't
absorb into the ternary code grid.

Apply this only to the wrapped adapters' ``delta_latent`` parameters — the
frozen base must not receive updates.
"""

from __future__ import annotations

import mlx.core as mx
from mlx.optimizers import Optimizer


class TSignSGD(Optimizer):
    """t-SignSGD: ``x ← clip(x - lr * sign(grad), -1, 1)``.

    Parameters
    ----------
    learning_rate
        Step size in latent units (LoTA-QAF defaults: 1e-3 to 1e-2 for adapters
        of rank-1 ternary deltas; tune per task).
    momentum
        Optional EMA of the gradient; ``0.0`` disables (paper default).
    clip
        Clip range for the latent. ``1.0`` matches the LoTA-QAF spec and the
        threshold used by :func:`tri_bonsai.lota.ternarize_ste`.
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        *,
        momentum: float = 0.0,
        clip: float = 1.0,
    ):
        super().__init__()
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum = float(momentum)
        self.clip = float(clip)

    def init_single(self, parameter: mx.array, state: dict) -> None:
        if self.momentum > 0:
            state["m"] = mx.zeros_like(parameter)

    def apply_single(
        self, gradient: mx.array, parameter: mx.array, state: dict
    ) -> mx.array:
        if self.momentum > 0:
            m = self.momentum * state["m"] + (1.0 - self.momentum) * gradient
            state["m"] = m
            direction = mx.sign(m)
        else:
            direction = mx.sign(gradient)
        updated = parameter - self.learning_rate * direction
        return mx.clip(updated, -self.clip, self.clip)

    def _maybe_schedule(self, name: str, value):
        # Mirror mlx.optimizers convention: scalar -> mx.array, callable -> schedule.
        if callable(value):
            setattr(self, f"_{name}_schedule", value)
            setattr(self, name, mx.array(value(0)))
        else:
            setattr(self, name, mx.array(value))
