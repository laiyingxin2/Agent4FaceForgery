#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${OPENAI_API_KEY:?must export OPENAI_API_KEY}"

python main.py \
  --phase 2 \
  --simulation_name "${SIMULATION_NAME:-a4ff_default}" \
  --n_social_agents "${N_SOCIAL_AGENTS:-6}" \
  --social_rounds "${SOCIAL_ROUNDS:-2}" \
  --blueprints_jsonl "${BLUEPRINTS_JSONL:-storage/blueprints.jsonl}" \
  --final_dataset_jsonl "${FINAL_DATASET_JSONL:-storage/final_dataset.jsonl}" \
  --execution_mode "${EXECUTION_MODE:-serial}" \
  --llm_model "${LLM_MODEL:-gpt-4o-mini}" \
  ${LLM_BASE_URL:+--llm_base_url "$LLM_BASE_URL"}
