#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

LOCOMOTION_PRIOR_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623"
LOCOMOTION_CKPT="${LOCOMOTION_PRIOR_DIR}/checkpoints/best.pt"

if [ ! -f "${LOCOMOTION_CKPT}" ]; then
  echo "[ERROR] 2ms locomotion checkpoint not found:"
  echo "  ${LOCOMOTION_CKPT}"
  exit 1
fi

# RSL-RL resume prefers checkpoint under logs/rsl_rl/<experiment>/<load_run>/.
# Use a symlink so the real source remains the locomotion prior checkpoint.
EXPERIMENT_NAME="hisaf_go2_flat_locomotion_basic"
RESUME_RUN_NAME="hisaf_resume_from_locomotion_2ms_best_model29600_for_3ms"
RESUME_DIR="logs/rsl_rl/${EXPERIMENT_NAME}/${RESUME_RUN_NAME}"
RESUME_CKPT_NAME="model_29600.pt"

mkdir -p "${RESUME_DIR}"
rm -f "${RESUME_DIR}/${RESUME_CKPT_NAME}"

ln -s "$(realpath "${LOCOMOTION_CKPT}")" "${RESUME_DIR}/${RESUME_CKPT_NAME}"

echo "============================================================"
echo "[HiSAF] Train 3m/s bidirectional locomotion from 2m/s locomotion best"
echo "LOCOMOTION_PRIOR_DIR=${LOCOMOTION_PRIOR_DIR}"
echo "LOCOMOTION_CKPT=${LOCOMOTION_CKPT}"
echo "RESUME_RUN_NAME=${RESUME_RUN_NAME}"
echo "RESUME_CKPT_NAME=${RESUME_CKPT_NAME}"
echo "RESUME_LINK=${RESUME_DIR}/${RESUME_CKPT_NAME}"
echo "TARGET SPEED_PROFILE=3ms"
echo "NUM_ENVS=4096"
echo "ADDITIONAL MAX_ITERS=20000"
echo "============================================================"

SPEED_PROFILE=3ms \
NUM_ENVS=4096 \
MAX_ITERS=20000 \
RUN_NAME=bidirectional_3ms_from_2ms_locomotion_best_4096env_20000iter \
EXTRA_ARGS="--resume --load_run ${RESUME_RUN_NAME} --checkpoint ${RESUME_CKPT_NAME}" \
bash train_basic_locomotion.sh
