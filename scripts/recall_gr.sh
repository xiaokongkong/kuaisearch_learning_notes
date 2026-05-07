#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ulimit -n 65535 2>/dev/null || true

RECALL_GR_GPUS="${RECALL_GR_GPUS:-1,2,3,4,5,6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${RECALL_GR_GPUS}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(python - <<'PY'
import os
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
print(len([x for x in visible.split(",") if x.strip()]) if visible else 1)
PY
)}"

echo "[recall_gr] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[recall_gr] nproc_per_node=${NPROC_PER_NODE}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" recall/GR/train.py \
  --corpus_file recall/data/item_text_codes.json \
  --train_file recall/data/query_item_code_train.json \
  --test_file recall/data/query_item_code_test.json \
  --code_file recall/data/embeddings/item_code.pt
