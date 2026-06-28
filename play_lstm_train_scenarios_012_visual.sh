#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Sequential visual play for Stage-A training scenarios.
# This runs scenario 0, then 1, then 2.
# Close the Isaac Sim window / let MAX_STEPS finish before the next starts.

MAX_STEPS="${MAX_STEPS:-3000}"
NUM_ENVS="${NUM_ENVS:-1}"

for SC in 0 1 2; do
  echo
  echo "============================================================"
  echo "[HiSAF] Running visual training scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" \
    bash play_lstm_train_scenario_visual.sh
done
