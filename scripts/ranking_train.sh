#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
ulimit -n 65535 2>/dev/null || true

CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes 1 \
  ranking/main.py \
  --model DCNv1 \
  --data_dir data \
  --batch_size 20000 \
  --num_epochs 20
