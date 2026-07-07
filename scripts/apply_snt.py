"""Apply an SNT trainable snapshot onto the base, merge, and save a deployable model.

Used for checkpoint selection: train_snt.py with --snapshot-every writes the
trainable params (log_mult + norm gains) at intervals; this script reconstructs
the full merged model for any snapshot so it can be evaluated. Codes stay
frozen, so every output is still the compact ternary format.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tri_bonsai.model import load_for_training  # noqa: E402
from tri_bonsai.scaletune import inject_scale_tuners, merge_scale_tuners  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--snapshot", required=True, help="path to trainable.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-norms", action="store_true")
    ap.add_argument("--tune-embeddings", action="store_true")
    args = ap.parse_args()

    loaded = load_for_training(args.base)
    loaded.model.update(
        tree_map(lambda a: a.astype(mx.float32), loaded.model.parameters())
    )
    inject_scale_tuners(loaded.model, tune_norms=not args.no_norms,
                        tune_embeddings=args.tune_embeddings)

    snap = mx.load(args.snapshot)
    loaded.model.update(tree_unflatten(list(snap.items())))

    report = merge_scale_tuners(loaded.model)
    assert report["max_code_drift"] == 0, f"codes drifted: {report['max_code_drift']}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.base)
    for p in src.iterdir():
        if p.suffix in {".safetensors", ".bin"}:
            continue
        dst = out / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    # Cast back to fp16 for a compact deployable artefact.
    weights = {k: v.astype(mx.float16) for k, v in tree_flatten(loaded.model.parameters())}
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    print(f"applied {args.snapshot} -> {out}  (mult range {report['mult_range']})")


if __name__ == "__main__":
    main()
