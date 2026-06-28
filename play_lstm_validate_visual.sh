#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Visual play validation set
# ============================================================
# Default scenario list:
#   0 1 2 3
#
# This is not "training scenario visualization"; this is play-time validation.
# It sequentially launches visual play for each scenario.
# ============================================================

SCENARIOS="${SCENARIOS:-0 1 2 3}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-3000}"
SAFE_EVAL="${SAFE_EVAL:-0}"

export HEADLESS=0

for SC in $SCENARIOS; do
  echo
  echo "============================================================"
  echo "[HiSAF] Visual play validation scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" SAFE_EVAL="$SAFE_EVAL" \
    bash play_lstm_validate_one.sh
done
