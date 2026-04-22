#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${OPENAI_API_KEY:?must export OPENAI_API_KEY}"

python main.py \
  --phase 1 \
  --simulation_name "${SIMULATION_NAME:-a4ff_default}" \
  --n_agents "${N_AGENTS:-4}" \
  --blueprints_per_agent "${BLUEPRINTS_PER_AGENT:-8}" \
  --ars_lambda "${ARS_LAMBDA:-0.5}" \
  --ars_warmup "${ARS_WARMUP:-10}" \
  --ars_quantile "${ARS_QUANTILE:-0.4}" \
  --xception_ckpt "${XCEPTION_CKPT:-storage/xception/best.pt}" \
  --llm_model "${LLM_MODEL:-gpt-4o-mini}" \
  ${LLM_BASE_URL:+--llm_base_url "$LLM_BASE_URL"}
