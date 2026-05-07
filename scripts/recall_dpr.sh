#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
ulimit -n 65535 2>/dev/null || true

accelerate launch recall/dpr/main.py \
  --corpus_path data/corpus.jsonl \
  --queries_file recall/data/test.queries.tsv \
  --qrels_file recall/data/test.qrels.tsv
