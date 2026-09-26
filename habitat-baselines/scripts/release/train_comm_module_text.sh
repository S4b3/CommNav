#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATA_CSV="${DATA_CSV:-${HB_ROOT}/communication_data/communication_data_prompts.csv}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${HB_ROOT}/comm_checkpoints/text/best_text_comm_checkpoint.pt}"
PRETRAINED_MODEL="${PRETRAINED_MODEL:-google-bert/bert-base-uncased}"
MAX_LENGTH="${MAX_LENGTH:-128}"

cd "${HB_ROOT}"
"${PYTHON_BIN}" communication_module_text_train.py \
  --data-csv "${DATA_CSV}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --pretrained-model "${PRETRAINED_MODEL}" \
  --max-length "${MAX_LENGTH}" \
  "$@"
