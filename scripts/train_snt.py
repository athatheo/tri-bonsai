"""Train a Ternary Bonsai model with Scale-Norm Tuning (SNT), then merge + save.

SNT freezes the ternary codes and trains the continuous per-group scales
(via ``log_mult``) plus RMSNorm gains with AdamW. Because the codes never move,
the merged model is byte-for-byte the same *format* as the base — same 2-bit
code payload, an updated FP16 scale table — so it stays compact and ternary.

Usage:
    python scripts/train_snt.py --base <dir> --train data/gsm8k_train.jsonl \
        --out out/snt-gsm8k --steps 400 --lr 5e-3 --grad-accum 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tri_bonsai.data import iter_batches, load_jsonl  # noqa: E402
from tri_bonsai.model import load_for_training  # noqa: E402
from tri_bonsai.scaletune import inject_scale_tuners, merge_scale_tuners  # noqa: E402
from tri_bonsai.train import loss_fn  # noqa: E402


def count_trainable(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400, help="optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--no-norms", action="store_true", help="tune scales only")
    ap.add_argument("--tune-embeddings", action="store_true",
                    help="also tune the FP16 embedding/LM-head (high capacity)")
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="save trainable snapshot every N opt steps (0=off)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"Loading {args.base}...")
    loaded = load_for_training(args.base)
    # Train in float32: the base is frozen so this only costs ~6.8 GB of weights
    # (fine on 64 GB unified memory) and eliminates the FP16 gradient overflow
    # that NaNs scale training through 28 layers.
    loaded.model.update(
        tree_map(lambda a: a.astype(mx.float32), loaded.model.parameters())
    )
    wrapped, norms = inject_scale_tuners(
        loaded.model, tune_norms=not args.no_norms,
        tune_embeddings=args.tune_embeddings,
    )
    n_train = count_trainable(loaded.model)
    print(f"wrapped {len(wrapped)} ternary projections; tuning {len(norms)} norms")
    print(f"trainable params: {n_train:,} "
          f"({n_train / 1.4e9 * 100:.2f}% of the 1.4B ternary weights)")

    records = load_jsonl(args.train)
    print(f"train examples: {len(records)}")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    loss_and_grad = nn.value_and_grad(loaded.model, loss_fn)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def snapshot(opt_step: int) -> None:
        """Save just the trainable params (log_mult + norm gains) — non-destructive."""
        snap = dict(tree_flatten(loaded.model.trainable_parameters()))
        d = out / f"snap-{opt_step}"
        d.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(d / "trainable.safetensors"), snap)

    micro_steps = args.steps * args.grad_accum
    step = 0
    accum = None
    start = time.time()
    done = False
    epoch = 0
    while not done:
        for batch in iter_batches(
            records, loaded.tokenizer,
            batch_size=1, max_seq_len=args.max_seq_len,
            shuffle_seed=args.seed + epoch,
        ):
            loss, grads = loss_and_grad(loaded.model, batch)
            mx.eval(loss)
            accum = grads if accum is None else tree_map(lambda a, b: a + b, accum, grads)

            if (step + 1) % args.grad_accum == 0:
                averaged = tree_map(lambda g: g / args.grad_accum, accum)
                averaged, gnorm = optim.clip_grad_norm(averaged, args.clip)
                opt.update(loaded.model, averaged)
                mx.eval(loaded.model.parameters(), opt.state)
                accum = None
                opt_step = (step + 1) // args.grad_accum
                if args.snapshot_every and opt_step % args.snapshot_every == 0:
                    snapshot(opt_step)

            if step % (args.log_every * args.grad_accum) == 0:
                el = time.time() - start
                print(f"opt_step={step // args.grad_accum:4d} loss={loss.item():.4f} "
                      f"elapsed={el:.1f}s", flush=True)

            step += 1
            if step >= micro_steps:
                done = True
                break
        epoch += 1

    # Merge: fold log_mult into the scales, codes unchanged.
    print("\nMerging scale tuners (codes frozen)...")
    report = merge_scale_tuners(loaded.model)
    print(f"  layers merged:   {report['layers_merged']}")
    print(f"  max code drift:  {report['max_code_drift']}  (MUST be ~0)")
    print(f"  multiplier range: [{report['mult_range'][0]:.3f}, {report['mult_range'][1]:.3f}]")

    # Save merged FP16 model (drop-in for mlx_lm).
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import shutil
    src = Path(args.base)
    for p in src.iterdir():
        if p.suffix in {".safetensors", ".bin"}:
            continue
        dst = out / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    weights = dict(tree_flatten(loaded.model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    print(f"saved merged model -> {out}")


if __name__ == "__main__":
    main()
