"""Scale-Norm Tuning (SNT): fine-tune a ternary model without touching the codes.

The failure mode of LoTA-QAF on a 1.58-bit base is that flipping ternary
**codes** has no slack — even 0.0014% of flips collapse the model. SNT sidesteps
this entirely: it freezes the codes and trains the *continuous* knobs that are
already part of the compact deployment format.

Each ternary weight is ``w = code * scale_g`` with ``code in {-1, 0, +1}`` and a
shared FP16 scale per group of 128. SNT introduces a per-group multiplicative
factor ``m_g = exp(log_mult_g)`` (init 1.0) and trains it by gradient descent:

    eff_w = base_weight * broadcast(m_g)

At merge time the new scale is simply ``scale_g * m_g`` and the codes are
**unchanged** — because ``(w·m) / (scale·m) = w/scale`` recovers the identical
codes. So the merged model has the exact same 2-bit code payload and an updated
FP16 scale table: same format, same size, provably still ternary.

This is grounded in Learned Step Size Quantization (Esser et al., ICLR 2020) and
L4Q (ACL 2025): the quantizer scale is a legitimate, differentiable model
parameter. SNT additionally unfreezes the RMSNorm gains (classic "LN-tuning"),
which are tiny (~124k params) and FP16 already.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .lota import _named_modules, broadcast_scale
from .model import GROUP_SIZE, TERNARY_PROJ_NAMES, codes_from_weight, recover_group_scales


class ScaleTuneLinear(nn.Module):
    """Wrap a frozen ternary ``nn.Linear`` with a trainable per-group log-multiplier.

    Trainable state is ``log_mult`` of shape ``[out, in // group_size]``,
    initialised to zero (multiplier = 1, model unchanged at init). The base
    weight is frozen; only the scales move.
    """

    def __init__(self, base: nn.Linear, *, group_size: int = GROUP_SIZE):
        super().__init__()
        if base.weight.shape[-1] % group_size != 0:
            raise ValueError(
                f"base input dim {base.weight.shape[-1]} not divisible by {group_size}"
            )
        self.base = base
        self.group_size = group_size
        out_dim, in_dim = base.weight.shape
        self.log_mult = mx.zeros((out_dim, in_dim // group_size), dtype=mx.float32)
        self.base.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        # Clamp the exponent so a transient large gradient can't push a group's
        # multiplier to inf (which would NaN the whole forward in low precision).
        # ±2 in log-space = multiplier in [0.135, 7.39], far wider than training
        # ever needs.
        mult = broadcast_scale(
            mx.exp(mx.clip(self.log_mult, -2.0, 2.0)).astype(self.base.weight.dtype),
            self.group_size,
        )
        eff_w = self.base.weight * mult
        out = x @ eff_w.T
        if "bias" in self.base and self.base.bias is not None:
            out = out + self.base.bias
        return out


def inject_scale_tuners(
    model: nn.Module,
    *,
    group_size: int = GROUP_SIZE,
    tune_norms: bool = True,
    tune_embeddings: bool = False,
) -> tuple[list[str], list[str]]:
    """Replace ternary projections with :class:`ScaleTuneLinear` and set trainability.

    Returns ``(wrapped_proj_names, tuned_norm_names)``. After this call the model
    is frozen except for every ``log_mult``, (optionally) every RMSNorm/LayerNorm
    ``weight``, and (optionally) the token-embedding / LM-head matrix.

    ``tune_embeddings`` unlocks the FP16 embedding (tied to the LM head in
    Qwen3-style models) — ~310M extra trainable params. The ternary projections
    stay frozen and ternary, so the compact 1.58-bit compute layers are
    untouched; only the input/output embedding (already full-precision in the
    deployed model) is adapted. This is the high-capacity lever for larger task
    gains.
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
            setattr(parent, child_name, ScaleTuneLinear(child, group_size=group_size))
            wrapped.append(qname)

    # Freeze the whole model, then unfreeze the continuous knobs.
    model.freeze(recurse=True)
    for _, module in _named_modules(model):
        if isinstance(module, ScaleTuneLinear):
            module.unfreeze(keys=["log_mult"], recurse=False)

    tuned_norms: list[str] = []
    if tune_norms:
        for name, module in _named_modules(model):
            # RMSNorm / LayerNorm expose a 1-D ``weight`` gain. Match by having a
            # ``weight`` param that is 1-D and a class name containing "Norm".
            cls = type(module).__name__
            if "Norm" in cls and hasattr(module, "weight"):
                w = module.weight
                if isinstance(w, mx.array) and w.ndim == 1:
                    module.unfreeze(keys=["weight"], recurse=False)
                    tuned_norms.append(name)

    if tune_embeddings:
        for name, module in _named_modules(model):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("embed_tokens", "lm_head") and hasattr(module, "weight"):
                w = module.weight
                if isinstance(w, mx.array) and w.ndim == 2:
                    module.unfreeze(keys=["weight"], recurse=False)

    return wrapped, tuned_norms


def merge_scale_tuners(model: nn.Module, *, group_size: int = GROUP_SIZE) -> dict:
    """Fold trained ``log_mult`` back into the ternary weights, in place.

    The codes are unchanged by construction; we materialise the new FP16 weight
    ``base * exp(log_mult)`` and verify the recovered codes are identical to the
    originals. Returns a small report dict.
    """
    targets: list[tuple[str, str, nn.Module, ScaleTuneLinear]] = []
    for parent_name, parent in _named_modules(model):
        children = parent.children() if hasattr(parent, "children") else {}
        for child_name, child in children.items():
            if isinstance(child, ScaleTuneLinear):
                qname = f"{parent_name}.{child_name}" if parent_name else child_name
                targets.append((qname, child_name, parent, child))

    max_code_drift = 0
    mult_lo, mult_hi = float("inf"), float("-inf")
    for qname, child_name, parent, layer in targets:
        base_w = layer.base.weight
        old_scale = recover_group_scales(base_w, group_size)
        old_codes = codes_from_weight(base_w, old_scale, group_size)

        mult = mx.exp(layer.log_mult).astype(base_w.dtype)
        new_w = base_w * broadcast_scale(mult, group_size)

        # Sanity: codes must be preserved (within rounding).
        new_scale = recover_group_scales(new_w, group_size)
        new_codes = codes_from_weight(new_w, new_scale, group_size)
        drift = int(mx.sum((new_codes != old_codes).astype(mx.int32)).item())
        max_code_drift = max(max_code_drift, drift)
        mult_lo = min(mult_lo, float(mx.min(mult).item()))
        mult_hi = max(mult_hi, float(mx.max(mult).item()))

        replacement = nn.Linear(new_w.shape[1], new_w.shape[0],
                                bias=("bias" in layer.base and layer.base.bias is not None))
        replacement.weight = new_w
        if "bias" in layer.base and layer.base.bias is not None:
            replacement.bias = layer.base.bias
        setattr(parent, child_name, replacement)

    return {
        "layers_merged": len(targets),
        "max_code_drift": max_code_drift,
        "mult_range": (mult_lo, mult_hi),
    }


def _immediate_children(module: nn.Module) -> dict[str, object]:
    if hasattr(module, "children") and callable(module.children):
        return module.children()
    return {}
