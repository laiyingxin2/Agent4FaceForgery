#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Profiles (fast, cached)
bash scripts/build_profiles.sh

# 2. Xception — skip if checkpoint exists
if [ ! -f storage/xception/best.pt ]; then
  bash scripts/train_xception.sh
fi

# 3. Phase 1 + Phase 2 in one pass
: "${OPENAI_API_KEY:?must export OPENAI_API_KEY}"
python main.py --phase 0 \
  --simulation_name "${SIMULATION_NAME:-a4ff_default}" \
  --n_agents "${N_AGENTS:-4}" \
  --blueprints_per_agent "${BLUEPRINTS_PER_AGENT:-16}" \
  --llm_model "${LLM_MODEL:-gpt-4o-mini}" \
  ${LLM_BASE_URL:+--llm_base_url "$LLM_BASE_URL"}
