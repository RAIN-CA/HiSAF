#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/stage_training_logs
mkdir -p /home/dion/tmp

ITERS="${ITERS:-8000}"
NUM_ENVS="${NUM_ENVS:-1024}"
MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_transformer}"
SCENARIOS="${SCENARIOS:-0,1,2,3}"
SUFFIX="${SUFFIX:-current_stage_dual_hidden_predictive_5step_3ms_basic_reward_${ITERS}iter_${NUM_ENVS}env}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/stage_training_logs/${SUFFIX}_${RUN_STAMP}.log"
PRE_DIR="/home/dion/tmp/hisaf_rl_pretrain_${SUFFIX}_${RUN_STAMP}"

mkdir -p "${PRE_DIR}"

cat > "${PRE_DIR}/launch_config.txt" <<EOF
created_at=$(date --iso-8601=seconds)
project_root=/home/dion/workplace/HiSAF/hisaf
task=Isaac-HiSAF-Go2-Avoidance-Direct-v0
model_type=${MODEL_TYPE}
num_envs=${NUM_ENVS}
iters=${ITERS}
scenarios=${SCENARIOS}
suffix=${SUFFIX}
log=${LOG}
training_mode=mixed_no_stageA
reward_profile=basic_abs
locomotion_mode=rsl_rl_checkpoint_3ms
locomotion_checkpoint=third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt
EOF

cat > "${PRE_DIR}/launch_command.sh" <<EOF
MODEL_TYPE=${MODEL_TYPE} \\
NUM_ENVS=${NUM_ENVS} \\
ITERS=${ITERS} \\
SCENARIOS=${SCENARIOS} \\
SUFFIX=${SUFFIX} \\
bash train_predictive_mixed_no_stageA.sh
EOF

git status --short > "${PRE_DIR}/git_status_short.txt" 2>/dev/null || true
git diff --stat > "${PRE_DIR}/git_diff_stat.txt" 2>/dev/null || true
git diff > "${PRE_DIR}/git_diff.patch" 2>/dev/null || true

echo "============================================================"
echo "[HiSAF] Predictive mixed training without Stage A"
echo "MODEL_TYPE=${MODEL_TYPE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "ITERS=${ITERS}"
echo "SCENARIOS=${SCENARIOS}"
echo "SUFFIX=${SUFFIX}"
echo "LOG=${LOG}"
echo "PRE_DIR=${PRE_DIR}"
echo "============================================================"

set +e
HISAF_USE_TRANSFORMER_MODEL=1 \
HISAF_MODEL_TYPE="${MODEL_TYPE}" \
HISAF_ENABLED_SCENARIOS="${SCENARIOS}" \
HISAF_EXPERIMENT_SUFFIX="${SUFFIX}" \
HISAF_SKRL_DEBUG_NONE=1 \
/isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/train.py \
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${ITERS}" \
  --headless \
  2>&1 | tee "${LOG}"
STATUS=${PIPESTATUS[0]}
set -e

BASE_RUN_DIR="logs/skrl/hisaf_go2_avoidance_direct"
RUN_DIR="$(find "${BASE_RUN_DIR}" -maxdepth 1 -type d \
  -name "*_ppo_torch_${SUFFIX}" \
  -printf "%T@ %p\n" 2>/dev/null \
  | sort -nr \
  | head -n 1 \
  | cut -d' ' -f2-)"

if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
  echo "[WARN] exact run dir not found for suffix=${SUFFIX}, falling back to latest predictive run"
  RUN_DIR="$(find "${BASE_RUN_DIR}" -maxdepth 1 -type d \
    -name "*predictive*" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-)"
fi

SUMMARY_DIR="/home/dion/tmp/hisaf_rl_summary_${SUFFIX}_${RUN_STAMP}"

if [ -n "${RUN_DIR}" ] && [ -d "${RUN_DIR}" ]; then
  python scripts/hisaf/summarize_rl_experiment.py \
    --project_root /home/dion/workplace/HiSAF/hisaf \
    --run_dir "${RUN_DIR}" \
    --out_dir "${SUMMARY_DIR}" \
    --suffix "${SUFFIX}" \
    --model_type "${MODEL_TYPE}" \
    --num_envs "${NUM_ENVS}" \
    --iters "${ITERS}" \
    --scenarios "${SCENARIOS}" \
    --status "${STATUS}" \
    --log_file "${LOG}" \
    --archive || true
else
  echo "[WARN] Could not summarize because RUN_DIR was not found."
fi

echo "============================================================"
if [ "${STATUS}" -eq 0 ]; then
  echo "[HiSAF] Training finished"
else
  echo "[HiSAF][ERROR] Training failed with status=${STATUS}"
fi
echo "LOG=${LOG}"
echo "RUN_DIR=${RUN_DIR:-<none>}"
echo "SUMMARY_DIR=${SUMMARY_DIR}"
echo "SUMMARY_ARCHIVE=${SUMMARY_DIR}.tar.gz"
echo "============================================================"

exit "${STATUS}"
