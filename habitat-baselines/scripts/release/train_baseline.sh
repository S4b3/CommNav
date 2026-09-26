#!/usr/bin/env bash

set -euo pipefail

NUM_ENVIRONMENTS="${NUM_ENVIRONMENTS:-24}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG_NAME="${CONFIG_NAME:-crowd_nav/plausible_navigation/train_baseline_release.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/baseline}"
TOTAL_NUM_STEPS="${TOTAL_NUM_STEPS:-200000000}"

run_habitat "${CONFIG_NAME}" \
  habitat_baselines.checkpoint_folder="${CHECKPOINT_DIR}" \
  habitat_baselines.eval_ckpt_path_dir="${CHECKPOINT_DIR}" \
  habitat_baselines.total_num_steps="${TOTAL_NUM_STEPS}" \
  "$@"
