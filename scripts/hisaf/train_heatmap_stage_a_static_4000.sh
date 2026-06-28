#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/stage_training_logs

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="tmp/stage_training_logs/stageA_static_heatmap_crossattn_4000iter_1024env_${RUN_STAMP}.log"

echo "============================================================"
echo "[HiSAF] Stage A static curriculum"
echo "MODEL=temporal_heatmap_crossattn"
echo "SCENARIOS=0,1,2"
echo "ITER=4000"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

HISAF_USE_TRANSFORMER_MODEL=1 \
HISAF_MODEL_TYPE=temporal_heatmap_crossattn \
HISAF_ENABLED_SCENARIOS=0,1,2 \
HISAF_EXPERIMENT_SUFFIX=stageA_static_heatmap \
HISAF_SKRL_DEBUG_NONE=1 \
/isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/train.py \
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
  --num_envs 1024 \
  --max_iterations 4000 \
  --headless \
  2>&1 | tee "$LOG_FILE"

echo "LOG_FILE=$LOG_FILE"
