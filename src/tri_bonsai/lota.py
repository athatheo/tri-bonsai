"""Ternary LoRA-style adapter (LoTA-QAF) for MLX.

Each ternary projection is wrapped by :class:`TernaryLoRALinear`, which keeps a
frozen view of the FP16 base weight and exposes a single trainable parameter
``delta_latent`` of the same shape. Forward pass:

* hard-ternarise ``delta_latent`` to ``{-1, 0, +1}`` via a threshold,
* scale by the base's per-group FP16 scale (broadcast from
  ``[out, in / G]`` to ``[out, in]``),
* add to the frozen base weight and run the linear.

A straight-through estimator passes gradients through the ternarisation step
unchanged, so the FP16 latent can be updated by sign-SGD (see :mod:`optim`).

The merge step (see :mod:`merge`) snaps the trained ternary delta into the
base's code grid, after which the adapter can be discarded.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .model import GROUP_SIZE, TERNARY_PROJ_NAMES, recover_group_scales

# Threshold for the hard ternarisation in the forward pass. Latent lives in
# [-1, 1] (t-SignSGD clips it), and τ=0.5 is the LoTA-QAF default.
TAU: float = 0.5


def ternarize_ste(x: mx.array, tau: float = TAU) -> mx.array:
    """Hard ternarise ``x`` to ``{-1, 0, +1}`` with a straight-through gradient.

    Forward: ``sign(x) * 1{|x| > tau}``.
    Backward: identity (gradient w.r.t. ``x`` is the upstream gradient).
    """
    hard = mx.sign(x) * (mx.abs(x) > tau).astype(x.dtype)
    return x + mx.stop_gradient(hard - x)


def broadcast_scale(scale: mx.array, group_size: int = GROUP_SIZE) -> mx.array:
    """Expand ``[out, in/G]`` group scales to ``[out, in]`` for elementwise use."""
    out_dim, n_groups = scale.shape
    return mx.broadcast_to(scale[:, :, None], (out_dim, n_groups, group_size)).reshape(
        out_dim, n_groups * group_size
    )


class TernaryLoRALinear(nn.Module):
    """LoTA-QAF adapter wrapping a frozen ``nn.Linear``.

    Trainable state is a single FP16 latent of shape ``[out, in]``. The latent
    is ternarised at every forward pass; the gradient flows through unchanged.
    """

    def __init__(self, base: nn.Linear, scale: mx.array, *, group_size: int = GROUP_SIZE):
        super().__init__()
        if base.weight.shape[-1] % group_size != 0:
            raise ValueError(
                f"base input dim {base.weight.shape[-1]} not divisible by {group_size}"
            )
        if scale.shape != (base.weight.shape[0], base.weight.shape[1] // group_size):
            raise ValueError(
                f"scale shape {scale.shape} incompatible with base weight "
                f"{base.weight.shape} at group size {group_size}"
            )
        self.base = base
        self.group_size = group_size
        # Stored as a buffer-like attribute: not trainable, broadcast each forward.
        self._scale = scale
        # Latent in [-1, 1]; t-SignSGD will clip after each update.
        self.delta_latent = mx.zeros_like(base.weight)
        # Freeze the base so optimizer state isn't allocated for it.
        self.base.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        d_t = ternarize_ste(self.delta_latent)
        eff_w = self.base.weight + d_t * broadcast_scale(self._scale, self.group_size)
        out = x @ eff_w.T
        if "bias" in self.base and self.base.bias is not None:
            out = out + self.base.bias
        return out


def inject_ternary_adapters(
    model: nn.Module,
    scales: dict[str, mx.array],
    *,
    group_size: int = GROUP_SIZE,
) -> list[str]:
    """Replace every ternary projection in ``model`` with a :class:`TernaryLoRALinear`.

    After injection the entire model is frozen and only the new
    ``delta_latent`` parameters are unfrozen — so a subsequent
    ``trainable_parameters()`` call returns only adapter weights.

    Returns the list of qualified names that were wrapped, in order, so callers
    can sanity-check coverage against ``scales``.
    """
    wrapped: list[str] = []
    for parent_name, parent in _named_modules(model):
        for child_name in list(_immediate_children(parent).keys()):
            if child_name not in TERNARY_PROJ_NAMES:
                continue
            child = getattr(parent, child_name)
            if not isinstance(child, nn.Linear):
                continue
            qname = f"{parent_name}.{child_name}" if parent_name else child_name
            scale = scales.get(qname)
            if scale is None:
                # Fall back to recomputing — keeps inject usable in isolation.
                scale = recover_group_scales(child.weight, group_size)
            wrapped_child = TernaryLoRALinear(child, scale, group_size=group_size)
            setattr(parent, child_name, wrapped_child)
            wrapped.append(qname)

    # Freeze everything (embed, norms, lm_head, frozen base weights stay
    # frozen), then unfreeze just the adapter latents.
    model.freeze(recurse=True)
    for _, module in _named_modules(model):
        if isinstance(module, TernaryLoRALinear):
            module.unfreeze(keys=["delta_latent"], recurse=False)
    return wrapped


def trainable_param_names(model: nn.Module) -> list[str]:
    """Return the fully-qualified names of every ``delta_latent`` in the model."""
    names: list[str] = []
    for name, module in _named_modules(model):
        if isinstance(module, TernaryLoRALinear):
            names.append(f"{name}.delta_latent" if name else "delta_latent")
    return names


def _named_modules(module: nn.Module, prefix: str = ""):
    """Yield ``(qualified_name, module)`` pairs depth-first."""
    yield prefix, module
    for child_name, child in _immediate_children(module).items():
        sub_prefix = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, list):
            for i, item in enumerate(child):
                if isinstance(item, nn.Module):
                    yield from _named_modules(item, f"{sub_prefix}.{i}")
        elif isinstance(child, nn.Module):
            yield from _named_modules(child, sub_prefix)


def _immediate_children(module: nn.Module) -> dict[str, object]:
    if hasattr(module, "children") and callable(module.children):
        return module.children()
    return {}
