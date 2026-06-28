#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="${HISAF_ROOT:-/home/dion/workplace/HiSAF/hisaf}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

cd "${HISAF_ROOT}"
mkdir -p tmp/basic_locomotion_logs

# Default: 1m/s bidirectional locomotion best/latest checkpoint
SPEED_PROFILE="${SPEED_PROFILE:-1ms}"
NUM_ENVS="${NUM_ENVS:-4}"

RUN_DIR="${RUN_DIR:-logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_01-53-16_bidirectional_1ms_4096env_20000iter}"
CHECKPOINT="${CHECKPOINT:-${RUN_DIR}/model_19999.pt}"

case "${SPEED_PROFILE}" in
  basic)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-Play-v0}"
    ;;
  1ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-Play-v0}"
    ;;
  2ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-Play-v0}"
    ;;
  3ms)
    TASK="${TASK:-Isaac-HiSAF-Go2-Flat-Locomotion-Basic-3ms-Play-v0}"
    ;;
  *)
    echo "[ERROR] Unknown SPEED_PROFILE=${SPEED_PROFILE}. Use: basic, 1ms, 2ms, 3ms"
    exit 2
    ;;
esac

if [ ! -f "${CHECKPOINT}" ]; then
  echo "[ERROR] checkpoint not found:"
  echo "  ${CHECKPOINT}"
  echo
  echo "Available checkpoints:"
  find logs/rsl_rl/hisaf_go2_flat_locomotion_basic -type f -name "*.pt" \
    -printf "%T@ %p\n" | sort -nr | head -n 20
  exit 1
fi

LOG="tmp/basic_locomotion_logs/play_best_${SPEED_PROFILE}_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF] Play best Go2 flat locomotion checkpoint"
echo "TASK=${TASK}"
echo "SPEED_PROFILE=${SPEED_PROFILE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "RUN_DIR=${RUN_DIR}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "LOG=${LOG}"
echo "============================================================"

set +e
"${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/rsl_rl/play_with_hisaf_tasks.py \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --checkpoint "${CHECKPOINT}" \
  2>&1 | tee "${LOG}"

STATUS=${PIPESTATUS[0]}
set -e

if [ "${STATUS}" -ne 0 ]; then
  echo "============================================================"
  echo "[HiSAF][ERROR] play failed with status=${STATUS}"
  echo "LOG=${LOG}"
  echo "============================================================"
  exit "${STATUS}"
fi

echo "============================================================"
echo "[HiSAF] play finished"
echo "LOG=${LOG}"
echo "============================================================"
