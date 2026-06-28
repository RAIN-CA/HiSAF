#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="${HISAF_ROOT:-/home/dion/workplace/HiSAF/hisaf}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

cd "${HISAF_ROOT}"
mkdir -p tmp/basic_locomotion_logs

SPEED_PROFILE="${SPEED_PROFILE:-basic}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_ITERS="${MAX_ITERS:-2}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-hisaf_go2_flat_locomotion_basic}"
RUN_NAME="${RUN_NAME:-smoke_basic_locomotion_${SPEED_PROFILE}_${MAX_ITERS}iter_${NUM_ENVS}env}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

case "${SPEED_PROFILE}" in
  basic)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-v0}"
    ;;
  1ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-v0}"
    ;;
  2ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0}"
    ;;
  3ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-v0}"
    ;;
  *)
    echo "[ERROR] Unknown SPEED_PROFILE=${SPEED_PROFILE}. Use: basic, 1ms, 2ms, 3ms"
    exit 2
    ;;
esac

LOG="tmp/basic_locomotion_logs/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF] Basic Go2 flat locomotion training"
echo "TASK=${TASK}"
echo "SPEED_PROFILE=${SPEED_PROFILE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERS=${MAX_ITERS}"
echo "EXPERIMENT_NAME=${EXPERIMENT_NAME}"
echo "RUN_NAME=${RUN_NAME}"
echo "EXTRA_ARGS=${EXTRA_ARGS:-<none>}"
echo "LOG=${LOG}"
echo "============================================================"

EXTRA_ARGS_ARRAY=()
if [ -n "${EXTRA_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS_ARRAY=(${EXTRA_ARGS})
fi

set +e
"${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/rsl_rl/train_with_hisaf_tasks.py \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${MAX_ITERS}" \
  --headless \
  --experiment_name "${EXPERIMENT_NAME}" \
  --run_name "${RUN_NAME}" \
  "${EXTRA_ARGS_ARRAY[@]}" \
  2>&1 | tee "${LOG}"

STATUS=${PIPESTATUS[0]}
set -e

if [ "${STATUS}" -ne 0 ]; then
  echo "============================================================"
  echo "[HiSAF][ERROR] Basic locomotion training failed with status=${STATUS}"
  echo "LOG=${LOG}"
  echo "============================================================"
  exit "${STATUS}"
fi

echo "============================================================"
echo "[HiSAF] Basic locomotion training finished"
echo "LOG=${LOG}"
echo "============================================================"
