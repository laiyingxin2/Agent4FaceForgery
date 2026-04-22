#!/usr/bin/env bash
# =============================================================================
#  Agent4FaceForgery — one-click end-to-end run
# =============================================================================
#  Runs Phase 1 (forgery blueprints + ARS) and Phase 2 (social interaction
#  simulation + δ labelling) back-to-back and writes a ready-to-train dataset
#  to ./storage/<sim_name>/final.jsonl.
#
#  Usage:
#      OPENAI_API_KEY=sk-...            \
#      FFPP_REAL=/path/to/original_seq  \
#      FFPP_FAKE=/path/to/manipulated_seq \
#      bash scripts/run_production.sh [N_AGENTS] [BP_PER_AGENT]
#
#  Optional env vars (with defaults):
#      PHASE2_MODE       original | enhanced                  (original)
#      PHASE2_N_ORDINARY extra ordinary users (enhanced only) (0)
#      PHASE2_DECOY_POSTS   decoy posts to inject             (0)
#      PHASE2_STEPS      time-steps per blueprint             (5)
#      LLM_MODEL         OpenAI-compatible model id           (gpt-4o-mini)
#      LLM_BASE_URL      OpenAI-compatible endpoint           (https://api.openai.com/v1)
#      SIM_NAME          run directory name under storage/    (prod_<ts>)
#      CUDA_VISIBLE_DEVICES                                   (0)
# =============================================================================
set -euo pipefail

# Always run from the repo root (parent of this script's "scripts/" dir).
cd "$(dirname "$0")/.."

: "${OPENAI_API_KEY:?must export OPENAI_API_KEY}"

N_AGENTS="${1:-4}"
BP_PER_AGENT="${2:-4}"
SIM_NAME="${SIM_NAME:-prod_$(date +%Y%m%d_%H%M)}"

PHASE2_MODE="${PHASE2_MODE:-original}"
PHASE2_N_ORD="${PHASE2_N_ORDINARY:-0}"
PHASE2_DECOY="${PHASE2_DECOY_POSTS:-0}"
PHASE2_STEPS="${PHASE2_STEPS:-5}"
LLM_MODEL="${LLM_MODEL:-gpt-4o-mini}"
LLM_BASE="${LLM_BASE_URL:-https://api.openai.com/v1}"

FFPP_REAL="${FFPP_REAL:-data/FF++/original_sequences}"
FFPP_FAKE="${FFPP_FAKE:-data/FF++/manipulated_sequences}"

STORAGE="storage/${SIM_NAME}"
mkdir -p "${STORAGE}/logs"

# The profile builder needs a manipulation tree; if the user has not
# provided one, create a tiny stub so profile construction does not fail.
if [ ! -d "${FFPP_FAKE}" ]; then
  echo "[warn] ${FFPP_FAKE} not found — creating method stub for profile builder"
  FFPP_FAKE="${STORAGE}/fake_stub"
  mkdir -p "${FFPP_FAKE}"/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/frames/000
  for m in Deepfakes Face2Face FaceSwap NeuralTextures; do
    dummy="${FFPP_FAKE}/$m/c23/frames/000/000.png"
    [ -s "$dummy" ] || python -c \
      "from PIL import Image; Image.new('RGB',(224,224),(128,128,128)).save('$dummy')"
  done
fi

echo "[run_production] sim=${SIM_NAME}  agents=${N_AGENTS}  bp/agent=${BP_PER_AGENT}  mode=${PHASE2_MODE}"

python -u main.py \
  --phase 0 \
  --simulation_name "${SIM_NAME}" \
  --n_agents "${N_AGENTS}" \
  --blueprints_per_agent "${BP_PER_AGENT}" \
  --phase2_backend population \
  --phase2_mode "${PHASE2_MODE}" \
  --phase2_n_ordinary "${PHASE2_N_ORD}" \
  --phase2_decoy_posts "${PHASE2_DECOY}" \
  --phase2_steps "${PHASE2_STEPS}" \
  --max_tool_chain 2 \
  --reflection_threshold 5 \
  --ars_lambda 0.5 --ars_warmup 4 --ars_tau_warmup 0.2 --ars_quantile 0.4 \
  --execution_mode serial \
  --ffpp_real "${FFPP_REAL}" \
  --ffpp_fake "${FFPP_FAKE}" \
  --profiles_csv   "${STORAGE}/profiles.csv" \
  --blueprints_jsonl "${STORAGE}/blueprints.jsonl" \
  --final_dataset_jsonl "${STORAGE}/final.jsonl" \
  --xception_ckpt "storage/xception/best.pt" \
  --llm_model   "${LLM_MODEL}" \
  --llm_base_url "${LLM_BASE}" \
  --log_dir "${STORAGE}/logs"

echo "[done] sim=${SIM_NAME}  see ${STORAGE}/final.jsonl"
