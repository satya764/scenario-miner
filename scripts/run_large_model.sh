#!/usr/bin/env bash
# Fix #66: one large model on the 24 held-out phrasings, same prompt (v2) as the recorded qwen3:8b run.
# Needs ANTHROPIC_API_KEY in the environment. About 30 calls, a few cents.
set -euo pipefail
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY first}"
MODEL="${1:-claude-sonnet-5-5}"
OUT="evals/search_runs/${MODEL}-holdout-v2.json"
SEARCH_PROVIDER=anthropic SEARCH_MODEL="$MODEL" uv run --extra anthropic scenario-miner evaluate data/val \
  --search --holdout --save "$OUT" --labels evals/labels_final_holdout.jsonl
echo "saved $OUT"
