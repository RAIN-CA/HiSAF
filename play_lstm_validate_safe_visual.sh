#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Visual validation with safe command clamp enabled.

SAFE_EVAL=1 \
bash play_lstm_validate_visual.sh
