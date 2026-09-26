#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATA_CSV="${DATA_CSV:-${HB_ROOT}/communication_data/communication_data_full.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${HB_ROOT}/comm_checkpoints/numeric}"

cd "${HB_ROOT}"
"${PYTHON_BIN}" communication_module_train.py \
  --data-csv "${DATA_CSV}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
