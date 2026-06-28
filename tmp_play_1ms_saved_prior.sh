#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SPEED_PROFILE=1ms \
NUM_ENVS=4 \
RUN_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623" \
CHECKPOINT="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623/checkpoints/best.pt" \
bash play_locomotion_best.sh
