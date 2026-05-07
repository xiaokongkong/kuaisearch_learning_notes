#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
ulimit -n 65535 2>/dev/null || true

torchrun --nproc_per_node=8 relevance/embedding/train.py relevance/embedding/config.json
