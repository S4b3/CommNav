#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG_NAME="${CONFIG_NAME:-crowd_nav/plausible_navigation/train_commnav.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/evaluation}"
EVAL_CKPT="${EVAL_CKPT:-${REPO_ROOT}/checkpoints/comm_nav/commnav_policy.pth}"
COMM_CKPT="${COMM_CKPT:-${HB_ROOT}/comm_checkpoints/numeric/comm_numeric_mlp.pth}"
COMM_MODE="${COMM_MODE:-numeric}"
TEST_EPISODE_COUNT="${TEST_EPISODE_COUNT:-400}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-1200}"
EXPLORE_REWARD="${EXPLORE_REWARD:-1.0}"

EXTRA_ARGS=(
  habitat_baselines.checkpoint_folder="${CHECKPOINT_DIR}"
  habitat_baselines.communication_mode="${COMM_MODE}"
  habitat_baselines.evaluate=True
  habitat_baselines.load_resume_state_config=False
  habitat_baselines.force_new_config=True
  habitat_baselines.test_episode_count="${TEST_EPISODE_COUNT}"
  habitat.environment.max_episode_steps="${MAX_EPISODE_STEPS}"
  habitat.simulator.kinematic_mode=False
  habitat.task.measurements.social_nav_reward.explore_reward="${EXPLORE_REWARD}"
)

if [[ ! -f "${EVAL_CKPT}" ]]; then
  echo "Navigation checkpoint not found: ${EVAL_CKPT}. Run python ${REPO_ROOT}/scripts/download_checkpoints.py or set EVAL_CKPT." >&2
  exit 2
fi
EXTRA_ARGS+=("habitat_baselines.eval_ckpt_path_dir=${EVAL_CKPT}")

if [[ "${COMM_MODE}" == "numeric" ]]; then
  COMM_CKPT="${COMM_CKPT:?Set COMM_CKPT for COMM_MODE=numeric}"
  EXTRA_ARGS+=("habitat_baselines.load_communication_weights=${COMM_CKPT}")
  EXTRA_ARGS+=("habitat_baselines.communication_numeric_device=${NUMERIC_COMM_DEVICE:-cpu}")
elif [[ "${COMM_MODE}" == "llm_text" ]]; then
  TEXT_COMM_CKPT="${TEXT_COMM_CKPT:-${HB_ROOT}/comm_checkpoints/text/comm_text_bert.pth}"
  EXTRA_ARGS+=("habitat_baselines.communication_text_checkpoint=${TEXT_COMM_CKPT}")
  EXTRA_ARGS+=("habitat_baselines.communication_text_encoder=${TEXT_COMM_ENCODER:-google-bert/bert-base-uncased}")
  EXTRA_ARGS+=("habitat_baselines.communication_text_max_length=${TEXT_MAX_LENGTH:-128}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_api_key_env=${LLM_API_KEY_ENV:-GEMINI_API_KEY}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_base_url=${LLM_BASE_URL:-https://generativelanguage.googleapis.com/v1beta/openai/}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_model=${LLM_MODEL:-gemini-2.0-flash}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_trajectory_length=${LLM_TRAJECTORY_LENGTH:-100}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_max_tokens=${LLM_MAX_TOKENS:-128}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_timeout_seconds=${LLM_TIMEOUT_SECONDS:-30}")
  EXTRA_ARGS+=("habitat_baselines.communication_llm_max_retries=${LLM_MAX_RETRIES:-2}")
else
  echo "COMM_MODE must be 'numeric' or 'llm_text', got '${COMM_MODE}'." >&2
  exit 2
fi

run_habitat "${CONFIG_NAME}" "${EXTRA_ARGS[@]}" "$@"
