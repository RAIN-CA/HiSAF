#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Headless play validation set
# ============================================================
# Use this for faster batch sanity checks.
# ============================================================

SCENARIOS="${SCENARIOS:-0 1 2 3}"
NUM_ENVS="${NUM_ENVS:-8}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAFE_EVAL="${SAFE_EVAL:-0}"

export HEADLESS=1

for SC in $SCENARIOS; do
  echo
  echo "============================================================"
  echo "[HiSAF] Headless play validation scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" SAFE_EVAL="$SAFE_EVAL" \
    bash play_lstm_validate_one.sh
done
