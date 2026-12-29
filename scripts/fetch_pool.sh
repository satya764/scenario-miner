#!/usr/bin/env bash
# A second slice of Argoverse 2 *train* (ids starting 08..0f) used as an unlabelled pool to mine
# from in the data-engine experiment (evals/engine/PLAN.md). Never mixed into data/train.
set -euo pipefail
DEST="${1:-data/pool}"
S5CMD="${S5CMD:-s5cmd}"
mkdir -p "$DEST"
for p in 08 09 0a 0b 0c 0d 0e 0f; do
  "$S5CMD" --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/train/${p}*" "$DEST/"
done
n=$(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
echo "$n scenarios in $DEST"
if [ "$n" != "6245" ]; then echo "expected 6245 scenarios" >&2; exit 1; fi
