#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"

cd "${HISAF_ROOT}"
mkdir -p tmp/stage_training_logs

MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm}"
NUM_ENVS="${NUM_ENVS:-1024}"

STAGE_A_ITERS="${STAGE_A_ITERS:-4000}"
STAGE_B_ITERS="${STAGE_B_ITERS:-4000}"

STAGE_A_SCENARIOS="${STAGE_A_SCENARIOS:-0,1,2}"
STAGE_B_SCENARIOS="${STAGE_B_SCENARIOS:-0,1,2,3}"

STAGE_A_SUFFIX="${STAGE_A_SUFFIX:-stageA_static_predictive_lstm_2ms}"
STAGE_B_SUFFIX="${STAGE_B_SUFFIX:-stageB_dynamic_predictive_lstm_2ms_from_stageA}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
STAGE_A_LOG="tmp/stage_training_logs/${STAGE_A_SUFFIX}_${STAGE_A_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"
STAGE_B_LOG="tmp/stage_training_logs/${STAGE_B_SUFFIX}_${STAGE_B_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"

find_latest_stage_run() {
  local suffix="$1"
  find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 \
    -type d \
    -name "*_ppo_torch_${suffix}" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
}

run_stage_a() {
  echo "============================================================"
  echo "[HiSAF] Stage A static curriculum: predictive LSTM 2m/s"
  echo "MODEL_TYPE=${MODEL_TYPE}"
  echo "SCENARIOS=${STAGE_A_SCENARIOS}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "ITERS=${STAGE_A_ITERS}"
  echo "LOG=${STAGE_A_LOG}"
  echo "============================================================"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_A_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_A_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/train.py \
    --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_A_ITERS}" \
    --headless \
    2>&1 | tee "${STAGE_A_LOG}"
}

get_stage_a_best_ckpt() {
  local run_dir
  run_dir="$(find_latest_stage_run "${STAGE_A_SUFFIX}")"

  if [ -z "${run_dir:-}" ] || [ ! -d "${run_dir}" ]; then
    echo "[ERROR] Could not find Stage A run for suffix=${STAGE_A_SUFFIX}" >&2
    exit 1
  fi

  local ckpt="${run_dir}/checkpoints/best_agent.pt"
  if [ ! -f "${ckpt}" ]; then
    echo "[ERROR] Could not find Stage A best checkpoint: ${ckpt}" >&2
    find "${run_dir}/checkpoints" -maxdepth 1 -type f -name "*.pt" -printf "%f %p\n" 2>/dev/null | sort >&2 || true
    exit 1
  fi

  echo "${ckpt}"
}

run_stage_b() {
  local stage_a_ckpt="$1"

  echo "============================================================"
  echo "[HiSAF] Stage B dynamic curriculum from Stage A: predictive LSTM 2m/s"
  echo "MODEL_TYPE=${MODEL_TYPE}"
  echo "SCENARIOS=${STAGE_B_SCENARIOS}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "ITERS=${STAGE_B_ITERS}"
  echo "STAGE_A_CKPT=${stage_a_ckpt}"
  echo "LOG=${STAGE_B_LOG}"
  echo "============================================================"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_B_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_B_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/train.py \
    --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_B_ITERS}" \
    --checkpoint "${stage_a_ckpt}" \
    --headless \
    2>&1 | tee "${STAGE_B_LOG}"
}

MODE="${1:-two_stage}"

case "${MODE}" in
  two_stage|all)
    run_stage_a
    STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  stage_a)
    run_stage_a
    ;;
  stage_b)
    STAGE_A_CKPT="${CHECKPOINT:-}"
    if [ -z "${STAGE_A_CKPT}" ]; then
      STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    fi
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  *)
    echo "Usage:"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh stage_a"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh stage_b"
    exit 2
    ;;
esac

STAGE_A_RUN="$(find_latest_stage_run "${STAGE_A_SUFFIX}" || true)"
STAGE_B_RUN="$(find_latest_stage_run "${STAGE_B_SUFFIX}" || true)"

echo "============================================================"
echo "[HiSAF] Training finished"
echo "STAGE_A_LOG=${STAGE_A_LOG}"
echo "STAGE_B_LOG=${STAGE_B_LOG}"
echo "STAGE_A_RUN=${STAGE_A_RUN:-<none>}"
[ -n "${STAGE_A_RUN:-}" ] && [ -f "${STAGE_A_RUN}/checkpoints/best_agent.pt" ] && echo "STAGE_A_BEST=${STAGE_A_RUN}/checkpoints/best_agent.pt"
echo "STAGE_B_RUN=${STAGE_B_RUN:-<none>}"
[ -n "${STAGE_B_RUN:-}" ] && [ -f "${STAGE_B_RUN}/checkpoints/best_agent.pt" ] && echo "STAGE_B_BEST=${STAGE_B_RUN}/checkpoints/best_agent.pt"
echo "============================================================"
