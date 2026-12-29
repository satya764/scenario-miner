#!/usr/bin/env bash
# Downloads the slice of Argoverse 2 Motion Forecasting used here: every validation scenario
# whose id starts with 0 (1,508 scenarios, about 370 MB). Public bucket, no account needed.
set -euo pipefail
DEST="${1:-data/val}"
S5CMD="${S5CMD:-s5cmd}"
mkdir -p "$DEST"
"$S5CMD" --no-sign-request cp "s3://argoverse/datasets/av2/motion-forecasting/val/0*" "$DEST/"
n=$(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
echo "$n scenarios in $DEST"
if [ "$n" != "1508" ]; then echo "expected 1508 scenarios" >&2; exit 1; fi
