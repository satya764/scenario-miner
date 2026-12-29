#!/usr/bin/env bash
# Downloads the training slice for the learned model: every Argoverse 2 *train* scenario whose id
# starts with 00..07 (about 1/32 of the train split: 6,340 scenarios, 1.6 GB). Kept separate
# from data/val so the model is never trained on a scenario it is scored on.
set -euo pipefail
DEST="${1:-data/train}"
S5CMD="${S5CMD:-s5cmd}"
mkdir -p "$DEST"
for p in 00 01 02 03 04 05 06 07; do
  "$S5CMD" --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/train/${p}*" "$DEST/"
done
n=$(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
echo "$n scenarios in $DEST"
if [ "$n" != "6340" ]; then echo "expected 6340 scenarios" >&2; exit 1; fi
