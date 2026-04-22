#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m Agent4FaceForgery.dataio.profiles_builder \
  --fake_root data/FF++/manipulated_sequences \
  --output storage/profiles.csv \
  --n_profiles "${N_PROFILES:-8}"
