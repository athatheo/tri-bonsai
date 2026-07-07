#!/usr/bin/env bash
# Apply each SNT snapshot, eval HumanEval pass@1 (greedy), print the trajectory.
# Usage: eval_trajectory_code.sh <snapshot_parent_dir> <base_dir>
set -euo pipefail
cd "$(dirname "$0")/.."

SNAP_DIR="${1:-out/snt-code}"
BASE="${2:-models/Ternary-Bonsai-1.7B-unpacked}"
PY=.venv/bin/python
TMP=/tmp/snt-code-traj

echo "snapshot,humaneval_pass1" > out/snt_code_trajectory.csv
for snap in $(ls -d "$SNAP_DIR"/snap-* | sort -t- -k2 -n); do
    step=$(basename "$snap" | cut -d- -f2)
    rm -rf "$TMP"
    $PY scripts/apply_snt.py --base "$BASE" --snapshot "$snap/trainable.safetensors" --out "$TMP" \
        > /dev/null 2>&1
    acc=$($PY scripts/eval_humaneval.py --model "$TMP" --samples 1 --temp 0 2>/dev/null \
          | grep -oE 'pass_at_n:  [0-9]+/[0-9]+ = [0-9.]+%' | grep -oE '[0-9.]+%' | tail -1)
    echo "step=$step  humaneval_pass1=$acc"
    echo "$step,$acc" >> out/snt_code_trajectory.csv
done
echo "--- trajectory written to out/snt_code_trajectory.csv ---"