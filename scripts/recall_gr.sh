#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
ulimit -n 65535 2>/dev/null || true

torchrun --nproc_per_node=8 recall/GR/train.py \
  --corpus_file recall/data/item_text_codes.json \
  --train_file recall/data/query_item_code_train.json \
  --test_file recall/data/query_item_code_test.json \
  --code_file recall/data/embeddings/item_code.pt
