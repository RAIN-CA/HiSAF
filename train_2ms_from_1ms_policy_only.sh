#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

EXPERIMENT_NAME="hisaf_go2_flat_locomotion_basic"
TASK="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-20000}"
RUN_NAME="${RUN_NAME:-bidirectional_2ms_from_1ms_policy_only_4096env_20000iter}"

LOCOMOTION_PRIOR_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623"
LOCOMOTION_CKPT="${LOCOMOTION_PRIOR_DIR}/checkpoints/best.pt"

if [ ! -f "${LOCOMOTION_CKPT}" ]; then
  echo "[ERROR] 1ms locomotion checkpoint not found:"
  echo "  ${LOCOMOTION_CKPT}"
  exit 1
fi

# RSL-RL resume wants checkpoint inside logs/rsl_rl/<experiment>/<load_run>/.
# Use symlink so the real source remains third_party/go2_locomotion.
RESUME_RUN_NAME="hisaf_resume_policy_only_from_1ms_best_for_2ms"
RESUME_DIR="logs/rsl_rl/${EXPERIMENT_NAME}/${RESUME_RUN_NAME}"
RESUME_CKPT_NAME="model_19999.pt"

mkdir -p "${RESUME_DIR}"
rm -f "${RESUME_DIR}/${RESUME_CKPT_NAME}"
ln -s "$(realpath "${LOCOMOTION_CKPT}")" "${RESUME_DIR}/${RESUME_CKPT_NAME}"

mkdir -p tmp/basic_locomotion_logs
LOG="tmp/basic_locomotion_logs/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF] Train 2m/s from 1m/s policy-only checkpoint"
echo "TASK=${TASK}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERS=${MAX_ITERS}"
echo "RUN_NAME=${RUN_NAME}"
echo "LOCOMOTION_CKPT=${LOCOMOTION_CKPT}"
echo "RESUME_RUN_NAME=${RESUME_RUN_NAME}"
echo "RESUME_CKPT_NAME=${RESUME_CKPT_NAME}"
echo "NOTE=optimizer state will NOT be loaded"
echo "LOG=${LOG}"
echo "============================================================"

set +e
"${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/rsl_rl/train_with_hisaf_tasks_policy_only.py \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${MAX_ITERS}" \
  --headless \
  --experiment_name "${EXPERIMENT_NAME}" \
  --run_name "${RUN_NAME}" \
  --resume \
  --load_run "${RESUME_RUN_NAME}" \
  --checkpoint "${RESUME_CKPT_NAME}" \
  2>&1 | tee "${LOG}"

STATUS=${PIPESTATUS[0]}
set -e

if [ "${STATUS}" -ne 0 ]; then
  echo "============================================================"
  echo "[HiSAF][ERROR] 2ms policy-only training failed with status=${STATUS}"
  echo "LOG=${LOG}"
  echo "============================================================"
  exit "${STATUS}"
fi

echo "============================================================"
echo "[HiSAF] 2ms policy-only training finished"
echo "LOG=${LOG}"
echo "============================================================"
