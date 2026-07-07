"""``tri-bonsai`` command-line entry point.

Sub-commands:

* ``train``   — fine-tune ternary adapters on a JSONL chat dataset.
* ``merge``   — fold a trained adapter into the base on the ternary grid.
* ``pack``    — export the merged model (FP16 / MLX-2bit / GGUF Q2_0).
* ``eval``    — run BFCL against a merged model directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import yaml

app = typer.Typer(help="Ternary-preserving fine-tuning for Ternary Bonsai models.")


@app.command()
def train(
    config: Path = typer.Option(..., "--config", "-c", help="YAML training config."),
    out: Optional[Path] = typer.Option(None, "--out", help="Override the config's out_dir."),
):
    """Run LoTA-QAF SFT with the supplied config."""
    from .train import TrainConfig
    from .train import train as run_train

    cfg_dict = yaml.safe_load(config.read_text())
    if out is not None:
        cfg_dict["out_dir"] = str(out)
    run_train(TrainConfig(**cfg_dict))


@app.command()
def merge(
    base: str = typer.Option(..., "--base", help="HF repo or local dir of the unpacked base."),
    adapter: Path = typer.Option(..., "--adapter", help="Path to a saved adapter directory."),
    out: Path = typer.Option(..., "--out", help="Where to write the merged FP16 model."),
    reflow: bool = typer.Option(False, "--reflow", help="Bump scales for saturating groups."),
):
    """Merge a trained adapter into the base on the ternary grid."""
    import mlx.core as mx

    from .lota import inject_ternary_adapters
    from .merge import merge_model
    from .model import load_for_training
    from .pack import save_fp16

    loaded = load_for_training(base)
    inject_ternary_adapters(loaded.model, loaded.scales)
    # Load adapter tensors into the wrapped layers.
    adapter_weights = mx.load(str(adapter / "adapter.safetensors"))
    loaded.model.update(_unflatten(adapter_weights))

    report = merge_model(loaded.model, reflow=reflow)
    typer.echo(
        f"merged {len(report.per_layer)} layers; "
        f"saturation rate = {report.saturation_rate:.4%}"
    )
    save_fp16(loaded.model, out, source_dir=_resolve_source_dir(base))


@app.command()
def pack(
    in_dir: Path = typer.Option(..., "--in-dir", help="Merged FP16 model directory."),
    out: Path = typer.Option(..., "--out", help="Output directory or file."),
    format: str = typer.Option("mlx-2bit", "--format", help="mlx-2bit | gguf-q2_0"),
    llama_cpp_root: Optional[Path] = typer.Option(
        None, "--llama-cpp-root", help="Path to llama.cpp clone (gguf only)."
    ),
):
    """Repack a merged model to a deployable format."""
    from mlx_lm.utils import load as _load

    from .pack import save_gguf_q2_0, save_mlx_2bit

    if format == "mlx-2bit":
        model, _ = _load(str(in_dir))
        save_mlx_2bit(model, out, source_dir=in_dir)
    elif format == "gguf-q2_0":
        if llama_cpp_root is None:
            raise typer.BadParameter("--llama-cpp-root required for gguf-q2_0")
        save_gguf_q2_0(in_dir, out, llama_cpp_root=llama_cpp_root)
    else:
        raise typer.BadParameter(f"unknown format: {format}")


@app.command()
def eval(
    model: Path = typer.Option(..., "--model", help="Path to a merged/packed model."),
    suite: str = typer.Option("bfcl_v3", "--suite"),
    gorilla_root: str = typer.Option("~/src/gorilla", "--gorilla-root"),
):
    """Score a merged model on BFCL."""
    from .eval_bfcl import BFCLConfig, run_bfcl

    results = run_bfcl(BFCLConfig(model_dir=str(model), suite=suite, gorilla_root=gorilla_root))
    typer.echo(f"results: {results}")


def _resolve_source_dir(repo_or_path: str) -> str:
    """Resolve an HF repo id to the local snapshot directory, or pass through a path."""
    p = Path(repo_or_path)
    if p.exists() and p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_or_path)


def _unflatten(flat: dict) -> dict:
    """Turn ``{'a.b.c': tensor}`` into a nested dict for ``Module.update``."""
    out: dict = {}
    for key, value in flat.items():
        parts = key.split(".")
        cur = out
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return out


if __name__ == "__main__":
    app()
