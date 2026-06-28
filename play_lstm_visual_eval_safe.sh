#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Convenience wrapper for visual safe evaluation.
# Defaults still visual, HEADLESS=0.

SAFE_EVAL=1 \
HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}" \
HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.8}" \
bash play_lstm_visual_eval.sh
