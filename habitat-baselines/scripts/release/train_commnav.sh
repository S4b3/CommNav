#!/usr/bin/env bash

set -euo pipefail

NUM_ENVIRONMENTS="${NUM_ENVIRONMENTS:-24}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG_NAME="${CONFIG_NAME:-crowd_nav/plausible_navigation/train_commnav.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/training/comm_nav}"
BASELINE_CKPT="${BASELINE_CKPT:-}"
COMM_CKPT="${COMM_CKPT:-}"
COMM_MODE="${COMM_MODE:-numeric}"
LOAD_RESUME_STATE_CONFIG="${LOAD_RESUME_STATE_CONFIG:-False}"
TOTAL_NUM_STEPS="${TOTAL_NUM_STEPS:-70000000}"

EXTRA_ARGS=(
  habitat_baselines.checkpoint_folder="${CHECKPOINT_DIR}"
  habitat_baselines.eval_ckpt_path_dir="${CHECKPOINT_DIR}"
  habitat_baselines.load_resume_state_config="${LOAD_RESUME_STATE_CONFIG}"
  habitat_baselines.total_num_steps="${TOTAL_NUM_STEPS}"
  habitat_baselines.communication_mode="${COMM_MODE}"
)

case "${LOAD_RESUME_STATE_CONFIG}" in
  False|false|0)
    BASELINE_CKPT="${BASELINE_CKPT:?Set BASELINE_CKPT for CommNav fine-tuning}"
    EXTRA_ARGS+=("habitat_baselines.load_agent_weights=${BASELINE_CKPT}")
    ;;
  True|true|1)
    if [[ -n "${BASELINE_CKPT}" ]]; then
      echo "BASELINE_CKPT cannot be combined with LOAD_RESUME_STATE_CONFIG=True; the checkpoint would be ignored." >&2
      exit 2
    fi
    ;;
  *)
    echo "LOAD_RESUME_STATE_CONFIG must be True or False, got '${LOAD_RESUME_STATE_CONFIG}'." >&2
    exit 2
    ;;
esac

if [[ "${COMM_MODE}" == "numeric" ]]; then
  COMM_CKPT="${COMM_CKPT:?Set COMM_CKPT for COMM_MODE=numeric}"
  EXTRA_ARGS+=("habitat_baselines.load_communication_weights=${COMM_CKPT}")
  EXTRA_ARGS+=("habitat_baselines.communication_numeric_device=${NUMERIC_COMM_DEVICE:-cpu}")
elif [[ "${COMM_MODE}" == "llm_text" ]]; then
  TEXT_COMM_CKPT="${TEXT_COMM_CKPT:?Set TEXT_COMM_CKPT for COMM_MODE=llm_text}"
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
