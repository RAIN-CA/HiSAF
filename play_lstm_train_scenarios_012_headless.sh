#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Headless batch check for Stage-A training scenarios 0,1,2.

MAX_STEPS="${MAX_STEPS:-2000}"
NUM_ENVS="${NUM_ENVS:-4}"

for SC in 0 1 2; do
  echo
  echo "============================================================"
  echo "[HiSAF] Running headless training scenario $SC"
  echo "============================================================"
  HEADLESS=1 SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" \
    bash play_lstm_train_scenario_visual.sh
done
