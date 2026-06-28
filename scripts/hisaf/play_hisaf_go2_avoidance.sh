#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"

TASK_NAME="Isaac-HiSAF-Go2-Avoidance-Direct-v0"

# Defaults
NUM_ENVS="${NUM_ENVS:-4}"
SCENARIO="${SCENARIO:--1}"        # -1 means task default/random scenarios
HEADLESS="${HEADLESS:-0}"         # 0 = visual play, 1 = headless
CHECKPOINT="${CHECKPOINT:-}"      # manually set checkpoint path if needed

cd "${HISAF_ROOT}"

echo "============================================================"
echo "[HiSAF] Play avoidance policy"
echo "TIME=$(date --iso-8601=seconds)"
echo "HISAF_ROOT=${HISAF_ROOT}"
echo "ISAACLAB_ROOT=${ISAACLAB_ROOT}"
echo "TASK_NAME=${TASK_NAME}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "SCENARIO=${SCENARIO}"
echo "HEADLESS=${HEADLESS}"
echo "============================================================"

if [ -z "${CHECKPOINT}" ]; then
  echo "[HiSAF] Searching latest checkpoint under ${HISAF_ROOT}/logs/skrl ..."

  CHECKPOINT="$(find "${HISAF_ROOT}/logs/skrl" -type f \( -name "*.pt" -o -name "*.pth" \) -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-)"

  if [ -z "${CHECKPOINT}" ]; then
    echo "[ERROR] No checkpoint found under ${HISAF_ROOT}/logs/skrl"
    echo "        You can manually run:"
    echo "        CHECKPOINT=/path/to/checkpoint.pt ./scripts/hisaf/play_hisaf_go2_avoidance.sh"
    exit 1
  fi
fi

echo "[HiSAF] Using checkpoint:"
echo "  ${CHECKPOINT}"

HEADLESS_ARGS=()
if [ "${HEADLESS}" = "1" ]; then
  HEADLESS_ARGS+=(--headless)
fi

# Optional scenario override.
# -1 = random / default enabled_scenarios.
# IsaacLab Hydra environment config overrides must use the env.* prefix.
SCENARIO_ARGS=()
if [ "${SCENARIO}" != "-1" ]; then
  SCENARIO_ARGS+=("env.force_scenario=${SCENARIO}")

  # For visual/debug play of dynamic scenarios, make the crossing obstacle
  # appear immediately so scenario 3/4/5 can be verified in the first seconds.
  if [ "${SCENARIO}" = "3" ] || [ "${SCENARIO}" = "4" ] || [ "${SCENARIO}" = "5" ]; then
    SCENARIO_ARGS+=("env.dynamic_obstacle_spawn_delay_min_s=0.0")
    SCENARIO_ARGS+=("env.dynamic_obstacle_spawn_delay_max_s=0.0")
  fi
fi

echo "============================================================"
echo "[HiSAF] Launching play..."
echo "============================================================"

"${ISAACLAB_ROOT}/isaaclab.sh" -p "${HISAF_ROOT}/scripts/skrl/play.py" \
  --task "${TASK_NAME}" \
  --num_envs "${NUM_ENVS}" \
  --checkpoint "${CHECKPOINT}" \
  "${HEADLESS_ARGS[@]}" \
  "${SCENARIO_ARGS[@]}"
