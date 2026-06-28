#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Headless batch evaluation wrapper.
# Usage:
#   SCENARIO=0 NUM_ENVS=4 MAX_STEPS=2000 bash play_lstm_headless_eval.sh

HEADLESS=1 \
bash play_lstm_visual_eval.sh
