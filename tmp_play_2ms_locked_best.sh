#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SPEED_PROFILE=2ms \
NUM_ENVS=4 \
RUN_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623" \
CHECKPOINT="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623/checkpoints/best.pt" \
bash play_locomotion_best.sh
