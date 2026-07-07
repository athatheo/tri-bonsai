#!/usr/bin/env bash
# Apply each SNT snapshot, eval on GSM8K, print the accuracy trajectory.
# Usage: eval_trajectory.sh <snapshot_parent_dir> <base_dir> <eval_jsonl>
set -euo pipefail
cd "$(dirname "$0")/.."

SNAP_DIR="${1:-out/snt-rft-large}"
BASE="${2:-models/Ternary-Bonsai-1.7B-unpacked}"
EVAL="${3:-data/gsm8k_eval.jsonl}"
APPLY_FLAGS="${4:-}"   # e.g. "--tune-embeddings"
PY=.venv/bin/python
TMP=/tmp/snt-traj-eval

echo "snapshot,accuracy" > out/snt_trajectory.csv
for snap in $(ls -d "$SNAP_DIR"/snap-* | sort -t- -k2 -n); do
    step=$(basename "$snap" | cut -d- -f2)
    rm -rf "$TMP"
    $PY scripts/apply_snt.py --base "$BASE" --snapshot "$snap/trainable.safetensors" --out "$TMP" \
        $APPLY_FLAGS > /dev/null 2>&1
    acc=$($PY scripts/eval_gsm8k.py --model "$TMP" --eval-jsonl "$EVAL" 2>/dev/null \
          | grep -oE 'accuracy: [0-9]+/[0-9]+ = [0-9.]+%' | grep -oE '[0-9.]+%' | tail -1)
    echo "step=$step  acc=$acc"
    echo "$step,$acc" >> out/snt_trajectory.csv
done
echo "--- trajectory written to out/snt_trajectory.csv ---"