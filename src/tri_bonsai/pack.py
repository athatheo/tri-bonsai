"""Export a merged Ternary Bonsai model back to a deployable format.

The merge step leaves the model with plain :class:`mlx.nn.Linear` modules whose
FP16 weights happen to lie on the ternary grid ``code * scale_g``. From there
we have two export targets:

* **FP16 safetensors** — byte-compatible with ``prism-ml/Ternary-Bonsai-*-unpacked``.
  Largest (3.4 GB for the 1.7B variant) but loadable by stock HuggingFace and
  ``mlx_lm.generate`` with zero code changes. This is the default.
* **MLX-2bit packed** — codes packed 4 weights per byte plus FP16 group scales,
  matching ``prism-ml/Ternary-Bonsai-*-mlx-2bit``. The :class:`Packer` interface
  is pluggable so PrismML's exact byte layout can be swapped in once their
  packing kernel ships.
* **GGUF Q2_0** — shells out to ``llama.cpp``'s ``convert_hf_to_gguf.py``.

Only the FP16 path is fully implemented here. The 2-bit and GGUF paths have
working scaffolds with the known unknowns called out explicitly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .lota import _named_modules
from .model import GROUP_SIZE, TERNARY_PROJ_NAMES, codes_from_weight, recover_group_scales


class Packer(Protocol):
    """Strategy for packing ternary codes into the deployment byte layout."""

    name: str

    def pack(self, codes: mx.array) -> mx.array:  # noqa: D401 — interface
        """Return packed ``uint8`` bytes; layout is implementation-defined."""


class MLXStockPacker:
    """Stock MLX-2bit packing: 4 codes/byte, codes mapped ``{-1,0,+1} -> {0,1,2}``.

    The fourth 2-bit value (``3``) is unused. This is the layout produced by
    :py:func:`mlx_lm.utils.quantize_model` with ``bits=2`` on a ternary tensor.
    If PrismML uses a different mapping or interleaved scale layout, replace
    this with a :class:`PrismPacker`.
    """

    name = "mlx-stock"

    def pack(self, codes: mx.array) -> mx.array:
        # codes: [out, in] int8 in {-1, 0, +1}; reshape to bytes of 4 codes each.
        offset = (codes + 1).astype(mx.uint8)
        out_dim, in_dim = offset.shape
        if in_dim % 4 != 0:
            raise ValueError(f"in_dim {in_dim} must be a multiple of 4 to pack 4/byte")
        grouped = offset.reshape(out_dim, in_dim // 4, 4)
        # Pack little-endian within each byte: pos0 in bits 0-1, pos3 in bits 6-7.
        packed = (
            grouped[:, :, 0]
            | (grouped[:, :, 1] << 2)
            | (grouped[:, :, 2] << 4)
            | (grouped[:, :, 3] << 6)
        )
        return packed


def save_fp16(model: nn.Module, out_dir: str | Path, source_dir: str | Path) -> Path:
    """Save the merged model as FP16 safetensors mirroring the unpacked repo.

    Tokenizer, ``config.json``, and other non-weight assets are copied from
    ``source_dir`` (the directory ``mlx_lm.utils.load`` originally read from).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files verbatim from the source so the output dir is a
    # drop-in replacement.
    src = Path(source_dir)
    for path in src.iterdir():
        if path.suffix in {".safetensors", ".bin"}:
            continue
        dst = out / path.name
        if path.is_dir():
            shutil.copytree(path, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(path, dst)

    # tree_flatten walks the parameter tree once and yields (dotted_name, tensor)
    # leaves — avoiding the recursive duplication that ``Module.parameters()``
    # would cause if iterated at every depth.
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    return out


def save_mlx_2bit(
    model: nn.Module,
    out_dir: str | Path,
    source_dir: str | Path,
    *,
    packer: Packer | None = None,
    group_size: int = GROUP_SIZE,
) -> Path:
    """Pack ternary projections to MLX-2bit and save with FP16 group scales.

    Other tensors (embeddings, norms, biases) are written as FP16 unchanged.
    """
    if packer is None:
        packer = MLXStockPacker()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Copy non-weight assets verbatim, as in :func:`save_fp16`.
    src = Path(source_dir)
    for path in src.iterdir():
        if path.suffix in {".safetensors", ".bin"}:
            continue
        dst = out / path.name
        if path.is_dir():
            shutil.copytree(path, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(path, dst)

    weights: dict[str, mx.array] = {}
    scales: dict[str, mx.array] = {}

    for name, module in _named_modules(model):
        if not isinstance(module, nn.Linear):
            # Leaf scan only — nested modules are handled by their own visit.
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in TERNARY_PROJ_NAMES:
            scale = recover_group_scales(module.weight, group_size)
            codes = codes_from_weight(module.weight, scale, group_size)
            weights[f"{name}.weight"] = packer.pack(codes)
            scales[f"{name}.scale"] = scale
            if "bias" in module and module.bias is not None:
                weights[f"{name}.bias"] = module.bias
        else:
            weights[f"{name}.weight"] = module.weight
            if "bias" in module and module.bias is not None:
                weights[f"{name}.bias"] = module.bias

    # Embeddings, norms, LM head — anything we didn't already encode as 2-bit
    # gets written verbatim at FP16.
    for name, value in tree_flatten(model.parameters()):
        if name in weights:
            continue
        weights[name] = value

    mx.save_safetensors(str(out / "model.safetensors"), weights)
    mx.save_safetensors(str(out / "scales.safetensors"), scales)

    # Record packer identity so the loader knows which layout to expect.
    (out / "tri_bonsai_pack.json").write_text(
        json.dumps({"packer": packer.name, "group_size": group_size}, indent=2)
    )
    return out


def save_gguf_q2_0(
    fp16_dir: str | Path,
    out_path: str | Path,
    *,
    llama_cpp_root: str | Path,
) -> Path:
    """Shell out to ``llama.cpp/convert_hf_to_gguf.py --outtype q2_0``.

    Requires an existing ``llama.cpp`` checkout; raises if the script isn't
    where we expect it.
    """
    script = Path(llama_cpp_root) / "convert_hf_to_gguf.py"
    if not script.exists():
        raise FileNotFoundError(f"llama.cpp convert script not found at {script}")
    cmd = [
        "python",
        str(script),
        str(fp16_dir),
        "--outfile",
        str(out_path),
        "--outtype",
        "q2_0",
    ]
    subprocess.run(cmd, check=True)
    return Path(out_path)
