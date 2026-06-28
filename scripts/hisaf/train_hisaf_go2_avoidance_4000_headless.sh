#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"

TASK_NAME="Isaac-HiSAF-Go2-Avoidance-Direct-v0"

# MultiMeshRayCaster + Go2 locomotion policy is heavier than plain locomotion.
# Start with 512. If stable, launch with NUM_ENVS=1024 ./script.sh
NUM_ENVS="${NUM_ENVS:-512}"
MAX_ITERATIONS="${MAX_ITERATIONS:-4000}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="hisaf_go2_avoidance_multimesh_${NUM_ENVS}env_${MAX_ITERATIONS}iter_${STAMP}"

LOG_ROOT="${HISAF_ROOT}/logs/hisaf_training"
LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"
mkdir -p "${LOG_ROOT}"

cd "${HISAF_ROOT}"

echo "============================================================"
echo "[HiSAF] Start headless avoidance training"
echo "TIME=$(date --iso-8601=seconds)"
echo "HISAF_ROOT=${HISAF_ROOT}"
echo "ISAACLAB_ROOT=${ISAACLAB_ROOT}"
echo "TASK_NAME=${TASK_NAME}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERATIONS=${MAX_ITERATIONS}"
echo "RUN_NAME=${RUN_NAME}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

echo "[HiSAF] Current task config lines:"
grep -n "action_space\|observation_space\|episode_length_s\|locomotion_policy_path\|radar_bev_use_multimesh_raycaster\|radar_bev_fallback_to_scaffold" \
  "${HISAF_ROOT}/source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py" || true

echo "============================================================"
echo "[HiSAF] Checking train.py args..."
echo "============================================================"

HELP_TEXT="$("${ISAACLAB_ROOT}/isaaclab.sh" -p "${HISAF_ROOT}/scripts/skrl/train.py" --help 2>&1 || true)"

echo "${HELP_TEXT}" | grep -E "max_iterations|num_envs|task|headless|experiment|run_name" || true

echo "============================================================"
echo "[HiSAF] Launching training..."
echo "============================================================"

if echo "${HELP_TEXT}" | grep -q -- "--max_iterations"; then
  echo "[HiSAF] Detected --max_iterations support. Using --max_iterations ${MAX_ITERATIONS}" | tee -a "${LOG_FILE}"

  "${ISAACLAB_ROOT}/isaaclab.sh" -p "${HISAF_ROOT}/scripts/skrl/train.py" \
    --task "${TASK_NAME}" \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${MAX_ITERATIONS}" \
    --headless \
    2>&1 | tee -a "${LOG_FILE}"

else
  echo "[HiSAF][WARN] --max_iterations not found in train.py --help." | tee -a "${LOG_FILE}"
  echo "[HiSAF][WARN] Falling back to config-default training length." | tee -a "${LOG_FILE}"
  echo "[HiSAF][WARN] If this is too short, edit agents/skrl_ppo_cfg.yaml trainer timesteps/rollouts directly." | tee -a "${LOG_FILE}"

  "${ISAACLAB_ROOT}/isaaclab.sh" -p "${HISAF_ROOT}/scripts/skrl/train.py" \
    --task "${TASK_NAME}" \
    --num_envs "${NUM_ENVS}" \
    --headless \
    2>&1 | tee -a "${LOG_FILE}"
fi

echo "============================================================"
echo "[HiSAF] Training command finished"
echo "TIME=$(date --iso-8601=seconds)"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

echo "[HiSAF] Recent SKRL outputs:"
find "${HISAF_ROOT}/logs/skrl" -maxdepth 5 \( -type f -o -type d \) 2>/dev/null | sort | tail -n 80 || true
