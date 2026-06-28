#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

EXPERIMENT_NAME="hisaf_go2_flat_locomotion_basic"
TASK="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-v0"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-20000}"
RUN_NAME="${RUN_NAME:-bidirectional_3ms_from_2ms_policy_only_4096env_20000iter}"

LOCOMOTION_PRIOR_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623"
LOCOMOTION_CKPT="${LOCOMOTION_PRIOR_DIR}/checkpoints/best.pt"

if [ ! -f "${LOCOMOTION_CKPT}" ]; then
  echo "[ERROR] 2ms locomotion checkpoint not found:"
  echo "  ${LOCOMOTION_CKPT}"
  exit 1
fi

if ! grep -q "transfer_type=policy_only_load_optimizer_false" "${LOCOMOTION_PRIOR_DIR}/metadata/train_metadata.txt" 2>/dev/null; then
  echo "[WARN] 2ms metadata does not explicitly show policy-only transfer."
  echo "Continuing because checkpoint exists, but please verify:"
  echo "  ${LOCOMOTION_PRIOR_DIR}/metadata/train_metadata.txt"
fi

# RSL-RL resume wants checkpoint inside logs/rsl_rl/<experiment>/<load_run>/.
# Use symlink so the real source remains third_party/go2_locomotion.
RESUME_RUN_NAME="hisaf_resume_policy_only_from_current_2ms_best_for_3ms"
RESUME_DIR="logs/rsl_rl/${EXPERIMENT_NAME}/${RESUME_RUN_NAME}"
RESUME_CKPT_NAME="model_2ms_policy_only_best.pt"

mkdir -p "${RESUME_DIR}"
rm -f "${RESUME_DIR}/${RESUME_CKPT_NAME}"
ln -s "$(realpath "${LOCOMOTION_CKPT}")" "${RESUME_DIR}/${RESUME_CKPT_NAME}"

mkdir -p tmp/basic_locomotion_logs
LOG="tmp/basic_locomotion_logs/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF] Train 3m/s from current 2m/s locomotion prior"
echo "TASK=${TASK}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERS=${MAX_ITERS}"
echo "RUN_NAME=${RUN_NAME}"
echo "LOCOMOTION_PRIOR_DIR=${LOCOMOTION_PRIOR_DIR}"
echo "LOCOMOTION_CKPT=${LOCOMOTION_CKPT}"
echo "RESUME_RUN_NAME=${RESUME_RUN_NAME}"
echo "RESUME_CKPT_NAME=${RESUME_CKPT_NAME}"
echo "NOTE=policy-only transfer; optimizer state will NOT be loaded"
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
  echo "[HiSAF][ERROR] 3ms policy-only training failed with status=${STATUS}"
  echo "LOG=${LOG}"
  echo "============================================================"
  exit "${STATUS}"
fi

echo "============================================================"
echo "[HiSAF] 3ms policy-only training finished"
echo "LOG=${LOG}"
echo "============================================================"
