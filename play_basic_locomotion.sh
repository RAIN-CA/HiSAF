#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="${HISAF_ROOT:-/home/dion/workplace/HiSAF/hisaf}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

cd "${HISAF_ROOT}"
mkdir -p tmp/basic_locomotion_logs

SPEED_PROFILE="${SPEED_PROFILE:-basic}"
NUM_ENVS="${NUM_ENVS:-32}"
CHECKPOINT="${CHECKPOINT:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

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

LOG="tmp/basic_locomotion_logs/play_${SPEED_PROFILE}_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF] Basic Go2 flat locomotion play"
echo "TASK=${TASK}"
echo "SPEED_PROFILE=${SPEED_PROFILE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "CHECKPOINT=${CHECKPOINT:-<auto latest by rsl_rl script>}"
echo "EXTRA_ARGS=${EXTRA_ARGS:-<none>}"
echo "LOG=${LOG}"
echo "============================================================"

EXTRA_ARGS_ARRAY=()
if [ -n "${EXTRA_ARGS}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS_ARRAY=(${EXTRA_ARGS})
fi

CMD=(
  "${ISAACLAB_ROOT}/isaaclab.sh"
  -p
  scripts/rsl_rl/play_with_hisaf_tasks.py
  --task "${TASK}"
  --num_envs "${NUM_ENVS}"
)

if [ -n "${CHECKPOINT}" ]; then
  CMD+=(--checkpoint "${CHECKPOINT}")
fi

CMD+=("${EXTRA_ARGS_ARRAY[@]}")

set +e
"${CMD[@]}" 2>&1 | tee "${LOG}"
STATUS=${PIPESTATUS[0]}
set -e

if [ "${STATUS}" -ne 0 ]; then
  echo "============================================================"
  echo "[HiSAF][ERROR] Basic locomotion play failed with status=${STATUS}"
  echo "LOG=${LOG}"
  echo "============================================================"
  exit "${STATUS}"
fi

echo "============================================================"
echo "[HiSAF] Basic locomotion play finished"
echo "LOG=${LOG}"
echo "============================================================"
