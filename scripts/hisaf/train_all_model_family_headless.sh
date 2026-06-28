#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ITERATIONS="${ITERATIONS:-6000}"

mkdir -p tmp/model_family_runs
mkdir -p tmp/model_family_runs/logs
mkdir -p tmp/model_family_runs/manifests

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_FILE="tmp/model_family_runs/model_family_summary_${RUN_STAMP}.txt"

get_env_count() {
  local model="$1"
  local fallback="$2"
  local f="tmp/model_capacity/max_env_${model}.txt"

  if [ -f "$f" ]; then
    local n
    n="$(cat "$f" | tr -dc '0-9')"
    if [ -n "$n" ] && [ "$n" -gt 0 ]; then
      echo "$n"
      return
    fi
  fi

  echo "$fallback"
}

GRU_ENVS="${GRU_ENVS:-$(get_env_count gru 1024)}"
LSTM_ENVS="${LSTM_ENVS:-$(get_env_count lstm 1024)}"
TEMPORAL_TRANSFORMER_ENVS="${TEMPORAL_TRANSFORMER_ENVS:-$(get_env_count temporal_transformer 512)}"
SPATIAL_TRANSFORMER_ENVS="${SPATIAL_TRANSFORMER_ENVS:-$(get_env_count transformer_spatial 512)}"

echo "============================================================" | tee -a "${SUMMARY_FILE}"
echo "[HiSAF] Train all model family under current reward" | tee -a "${SUMMARY_FILE}"
echo "RUN_STAMP=${RUN_STAMP}" | tee -a "${SUMMARY_FILE}"
echo "ITERATIONS=${ITERATIONS}" | tee -a "${SUMMARY_FILE}"
echo "GRU_ENVS=${GRU_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "LSTM_ENVS=${LSTM_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "TEMPORAL_TRANSFORMER_ENVS=${TEMPORAL_TRANSFORMER_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "SPATIAL_TRANSFORMER_ENVS=${SPATIAL_TRANSFORMER_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"

run_one() {
  local model="$1"
  local envs="$2"

  local start_time
  start_time="$(date --iso-8601=seconds)"

  local log="tmp/model_family_runs/logs/train_${model}_${ITERATIONS}iter_${envs}env_${RUN_STAMP}.log"
  local manifest="tmp/model_family_runs/manifests/manifest_${model}_${ITERATIONS}iter_${envs}env_${RUN_STAMP}.txt"

  echo | tee -a "${SUMMARY_FILE}"
  echo "============================================================" | tee -a "${SUMMARY_FILE}"
  echo "[HiSAF] START MODEL_TYPE=${model}" | tee -a "${SUMMARY_FILE}"
  echo "MODEL_TYPE=${model}" | tee -a "${SUMMARY_FILE}"
  echo "NUM_ENVS=${envs}" | tee -a "${SUMMARY_FILE}"
  echo "ITERATIONS=${ITERATIONS}" | tee -a "${SUMMARY_FILE}"
  echo "START_TIME=${start_time}" | tee -a "${SUMMARY_FILE}"
  echo "LOG=${log}" | tee -a "${SUMMARY_FILE}"
  echo "============================================================" | tee -a "${SUMMARY_FILE}"

  set +e
  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${model}" \
  NUM_ENVS="${envs}" \
  MAX_ITERATIONS="${ITERATIONS}" \
  ./scripts/hisaf/train_hisaf_go2_avoidance_headless.sh \
    2>&1 | tee "${log}"
  status=${PIPESTATUS[0]}
  set -e

  local end_time
  end_time="$(date --iso-8601=seconds)"

  local latest_run=""
  latest_run="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 2 -type d -name '*_ppo_torch' \
    -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

  {
    echo "MODEL_TYPE=${model}"
    echo "NUM_ENVS=${envs}"
    echo "ITERATIONS=${ITERATIONS}"
    echo "STATUS=${status}"
    echo "START_TIME=${start_time}"
    echo "END_TIME=${end_time}"
    echo "LOG=${log}"
    echo "RUN_DIR=${latest_run}"
    echo "BEST_CKPT=${latest_run}/checkpoints/best_agent.pt"
    echo "FINAL_AGENT_GLOB=${latest_run}/checkpoints/agent_*.pt"
  } | tee "${manifest}" >/dev/null

  echo "[HiSAF] END MODEL_TYPE=${model} STATUS=${status}" | tee -a "${SUMMARY_FILE}"
  echo "MANIFEST=${manifest}" | tee -a "${SUMMARY_FILE}"
  echo "RUN_DIR=${latest_run}" | tee -a "${SUMMARY_FILE}"
  echo "BEST_CKPT=${latest_run}/checkpoints/best_agent.pt" | tee -a "${SUMMARY_FILE}"

  if [ "${status}" -ne 0 ]; then
    echo "[ERROR] Training failed for MODEL_TYPE=${model}, stopping sequence." | tee -a "${SUMMARY_FILE}"
    exit "${status}"
  fi
}

run_one gru "${GRU_ENVS}"
run_one lstm "${LSTM_ENVS}"
run_one temporal_transformer "${TEMPORAL_TRANSFORMER_ENVS}"
run_one transformer_spatial "${SPATIAL_TRANSFORMER_ENVS}"

echo | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"
echo "[DONE] All model family training complete" | tee -a "${SUMMARY_FILE}"
echo "SUMMARY_FILE=${SUMMARY_FILE}" | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"

ls -lh tmp/model_family_runs/logs/
ls -lh tmp/model_family_runs/manifests/
