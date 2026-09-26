#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${HB_ROOT}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
WRITER_TYPE="${WRITER_TYPE:-tb}"
NUM_ENVIRONMENTS="${NUM_ENVIRONMENTS:-1}"
SEED="${SEED:-100}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${HB_ROOT}/tb}"
VIDEO_DIR="${VIDEO_DIR:-${HB_ROOT}/video}"

run_habitat() {
  local config_name="$1"
  shift

  cd "${HB_ROOT}"
  "${PYTHON_BIN}" -u -m habitat_baselines.run \
    --config-name="${config_name}" \
    habitat_baselines.tensorboard_dir="${TENSORBOARD_DIR}" \
    habitat_baselines.video_dir="${VIDEO_DIR}" \
    habitat_baselines.writer_type="${WRITER_TYPE}" \
    habitat_baselines.num_environments="${NUM_ENVIRONMENTS}" \
    habitat.seed="${SEED}" \
    "$@"
}
