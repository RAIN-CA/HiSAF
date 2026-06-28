#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SOURCE_RUN_NAME="2026-06-23_01-53-16_bidirectional_1ms_4096env_20000iter"
SOURCE_CKPT_NAME="model_19999.pt"
SOURCE_CKPT_PATH="logs/rsl_rl/hisaf_go2_flat_locomotion_basic/${SOURCE_RUN_NAME}/${SOURCE_CKPT_NAME}"

if [ ! -f "${SOURCE_CKPT_PATH}" ]; then
  echo "[ERROR] source checkpoint not found:"
  echo "  ${SOURCE_CKPT_PATH}"
  exit 1
fi

echo "============================================================"
echo "[HiSAF] Train 2m/s bidirectional locomotion from 1m/s run checkpoint"
echo "SOURCE_RUN_NAME=${SOURCE_RUN_NAME}"
echo "SOURCE_CKPT_NAME=${SOURCE_CKPT_NAME}"
echo "SOURCE_CKPT_PATH=${SOURCE_CKPT_PATH}"
echo "============================================================"

SPEED_PROFILE=2ms \
NUM_ENVS=4096 \
MAX_ITERS=20000 \
RUN_NAME=bidirectional_2ms_from_1ms_model19999_4096env_20000iter \
EXTRA_ARGS="--resume --load_run ${SOURCE_RUN_NAME} --checkpoint ${SOURCE_CKPT_NAME}" \
bash train_basic_locomotion.sh
