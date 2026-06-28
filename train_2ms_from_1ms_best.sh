#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SOURCE_RUN="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623"
SOURCE_CKPT="${SOURCE_RUN}/checkpoints/best.pt"

if [ ! -f "${SOURCE_CKPT}" ]; then
  echo "[ERROR] source checkpoint not found:"
  echo "  ${SOURCE_CKPT}"
  exit 1
fi

echo "============================================================"
echo "[HiSAF] Train 2m/s bidirectional locomotion from 1m/s best"
echo "SOURCE_CKPT=${SOURCE_CKPT}"
echo "============================================================"

SPEED_PROFILE=2ms \
NUM_ENVS=4096 \
MAX_ITERS=20000 \
RUN_NAME=bidirectional_2ms_from_1ms_best_4096env_20000iter \
EXTRA_ARGS="--resume --checkpoint ${SOURCE_CKPT}" \
bash train_basic_locomotion.sh
