#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="${HISAF_ROOT:-/home/dion/workplace/HiSAF/hisaf}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/isaac-sim/workplace/IsaacLab}"

cd "${HISAF_ROOT}"
mkdir -p tmp/e2e_training_logs

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-Direct-v0}"
MODEL_TYPE="${MODEL_TYPE:-e2e_locomotion}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_ITERS="${MAX_ITERS:-2}"
SCENARIOS="${SCENARIOS:-0,1,2}"
ROAD_DIM="${ROAD_DIM:-0}"
SUFFIX="${SUFFIX:-e2e_model_smoke_on_baseline_task}"

LOG="tmp/e2e_training_logs/${SUFFIX}_${MAX_ITERS}iter_${NUM_ENVS}env_$(date +%Y%m%d_%H%M%S).log"

echo "============================================================"
echo "[HiSAF E2E] training launcher"
echo "TASK=${TASK}"
echo "MODEL_TYPE=${MODEL_TYPE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERS=${MAX_ITERS}"
echo "SCENARIOS=${SCENARIOS}"
echo "ROAD_DIM=${ROAD_DIM}"
echo "SUFFIX=${SUFFIX}"
echo "LOG=${LOG}"
echo "============================================================"

HISAF_USE_TRANSFORMER_MODEL=1 \
HISAF_MODEL_TYPE="${MODEL_TYPE}" \
HISAF_E2E_ROAD_DIM="${ROAD_DIM}" \
HISAF_ENABLED_SCENARIOS="${SCENARIOS}" \
HISAF_EXPERIMENT_SUFFIX="${SUFFIX}" \
HISAF_SKRL_DEBUG_NONE=1 \
"${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/train.py \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${MAX_ITERS}" \
  --headless \
  2>&1 | tee "${LOG}"

echo "============================================================"
echo "[HiSAF E2E] finished"
echo "LOG=${LOG}"
echo "============================================================"
