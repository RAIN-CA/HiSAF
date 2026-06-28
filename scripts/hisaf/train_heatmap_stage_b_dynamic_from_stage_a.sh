#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/stage_training_logs

# Use provided checkpoint if set, otherwise latest Stage A best_agent.pt.
if [ -n "${CHECKPOINT:-}" ]; then
  STAGE_A_CKPT="${CHECKPOINT}"
else
  STAGE_A_RUN="$(
    find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d -name "*_ppo_torch_stageA_static_heatmap" -printf "%T@ %p\n" 2>/dev/null \
      | sort -nr \
      | head -n 1 \
      | cut -d' ' -f2-
  )"

  if [ -z "${STAGE_A_RUN:-}" ] || [ ! -d "${STAGE_A_RUN}" ]; then
    echo "[ERROR] Could not find Stage A run directory."
    echo "Expected pattern:"
    echo "  logs/skrl/hisaf_go2_avoidance_direct/*_ppo_torch_stageA_static_heatmap"
    exit 1
  fi

  STAGE_A_CKPT="${STAGE_A_RUN}/checkpoints/best_agent.pt"
fi

if [ ! -f "${STAGE_A_CKPT}" ]; then
  echo "[ERROR] Stage A checkpoint does not exist: ${STAGE_A_CKPT}"
  exit 1
fi

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="tmp/stage_training_logs/stageB_dynamic_crossing_heatmap_from_stageA_6000iter_1024env_${RUN_STAMP}.log"

echo "============================================================"
echo "[HiSAF] Stage B dynamic crossing curriculum"
echo "MODEL=temporal_heatmap_crossattn"
echo "SCENARIOS=0,1,2,3"
echo "RESUME=${STAGE_A_CKPT}"
echo "ITER=${MAX_ITERATIONS:-6000}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

HISAF_USE_TRANSFORMER_MODEL=1 \
HISAF_MODEL_TYPE=temporal_heatmap_crossattn \
HISAF_ENABLED_SCENARIOS=0,1,2,3 \
HISAF_EXPERIMENT_SUFFIX=stageB_dynamic_crossing_from_stageA \
HISAF_SKRL_DEBUG_NONE=1 \
/isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/train.py \
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
  --num_envs "${NUM_ENVS:-1024}" \
  --max_iterations "${MAX_ITERATIONS:-6000}" \
  --checkpoint "${STAGE_A_CKPT}" \
  --headless \
  2>&1 | tee "$LOG_FILE"

echo "LOG_FILE=$LOG_FILE"
