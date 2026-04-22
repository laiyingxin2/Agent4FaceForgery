#!/usr/bin/env bash
# =============================================================================
#  Train the Xception binary classifier (real-vs-fake) on FF++ c23 frames.
#  The resulting storage/xception/best.pt is the external detector used as
#  s_disc inside the ARS scoring of Phase 1.
#
#  Required env vars (or args):
#      FFPP_REAL       path to FF++ original_sequences root
#      FFPP_FAKE       path to FF++ manipulated_sequences root
#
#  Optional tunables (env vars):
#      EPOCHS              (6)
#      BATCH_SIZE          (32)
#      NUM_WORKERS         (4)
#      FRAMES_PER_VIDEO    (8)
#      MAX_PER_CLASS       (20000)   — balances real/fake counts
#      LR                  (1e-4)
#      CUDA_VISIBLE_DEVICES (0)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

FFPP_REAL="${FFPP_REAL:-data/FF++/original_sequences}"
FFPP_FAKE="${FFPP_FAKE:-data/FF++/manipulated_sequences}"

python -m detectors.xception_train \
  --ffpp_real  "${FFPP_REAL}" \
  --ffpp_fake  "${FFPP_FAKE}" \
  --out_ckpt   storage/xception/best.pt \
  --epochs          "${EPOCHS:-6}" \
  --batch_size      "${BATCH_SIZE:-32}" \
  --num_workers     "${NUM_WORKERS:-4}" \
  --frames_per_video "${FRAMES_PER_VIDEO:-8}" \
  --max_per_class   "${MAX_PER_CLASS:-20000}" \
  --lr              "${LR:-1e-4}" \
  --amp
