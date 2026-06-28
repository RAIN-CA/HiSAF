#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ITERATIONS="${ITERATIONS:-6000}"

mkdir -p tmp/model_capacity
mkdir -p tmp/model_family_runs
mkdir -p tmp/model_family_runs/logs
mkdir -p tmp/model_family_runs/manifests
mkdir -p tmp/model_family_runs/artifacts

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

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_FILE="tmp/model_family_runs/temporal_three_summary_${RUN_STAMP}.txt"

echo "============================================================" | tee -a "${SUMMARY_FILE}"
echo "[HiSAF] Train three temporal models under current reward" | tee -a "${SUMMARY_FILE}"
echo "RUN_STAMP=${RUN_STAMP}" | tee -a "${SUMMARY_FILE}"
echo "ITERATIONS=${ITERATIONS}" | tee -a "${SUMMARY_FILE}"
echo "GRU_ENVS=${GRU_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "LSTM_ENVS=${LSTM_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "TEMPORAL_TRANSFORMER_ENVS=${TEMPORAL_TRANSFORMER_ENVS}" | tee -a "${SUMMARY_FILE}"
echo "SKIPPED=transformer_spatial" | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"

save_artifacts() {
  local model="$1"
  local envs="$2"
  local iterations="$3"
  local run_dir="$4"
  local log="$5"
  local status="$6"
  local start_time="$7"
  local end_time="$8"

  local run_name
  run_name="$(basename "${run_dir}")"

  local artifact_dir="tmp/model_family_runs/artifacts/${model}/${RUN_STAMP}_${iterations}iter_${envs}env"
  mkdir -p "${artifact_dir}"
  mkdir -p "${artifact_dir}/params"
  mkdir -p "${artifact_dir}/tensorboard_scalars"
  mkdir -p "${artifact_dir}/code_snapshot"

  cp -av "${log}" "${artifact_dir}/train.log" 2>/dev/null || true
  cp -av "${run_dir}/params" "${artifact_dir}/params" 2>/dev/null || true
  cp -av "${run_dir}"/events.out.tfevents.* "${artifact_dir}/" 2>/dev/null || true

  cp -av source/hisaf/hisaf/learning/models "${artifact_dir}/code_snapshot/models" 2>/dev/null || true
  cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py "${artifact_dir}/code_snapshot/go2_avoidance_env.py" 2>/dev/null || true
  cp -av scripts/skrl/train.py "${artifact_dir}/code_snapshot/train.py" 2>/dev/null || true
  cp -av scripts/hisaf/train_hisaf_go2_avoidance_headless.sh "${artifact_dir}/code_snapshot/train_hisaf_go2_avoidance_headless.sh" 2>/dev/null || true

  find "${run_dir}/checkpoints" -maxdepth 1 -type f -printf "%T@ %p | %s bytes\n" 2>/dev/null \
    | sort -nr > "${artifact_dir}/checkpoint_index.txt" || true

  python scripts/hisaf/extract_tb_scalars.py \
    --run_dir "${run_dir}" \
    --out_dir "${artifact_dir}/tensorboard_scalars" \
    2>&1 | tee "${artifact_dir}/extract_tb_scalars.log" || true

  local manifest="tmp/model_family_runs/manifests/manifest_${model}_${iterations}iter_${envs}env_${RUN_STAMP}.txt"
  {
    echo "MODEL_TYPE=${model}"
    echo "NUM_ENVS=${envs}"
    echo "ITERATIONS=${iterations}"
    echo "STATUS=${status}"
    echo "START_TIME=${start_time}"
    echo "END_TIME=${end_time}"
    echo "LOG=${log}"
    echo "RUN_DIR=${run_dir}"
    echo "RUN_NAME=${run_name}"
    echo "BEST_CKPT=${run_dir}/checkpoints/best_agent.pt"
    echo "ARTIFACT_DIR=${artifact_dir}"
    echo "TENSORBOARD_SCALARS=${artifact_dir}/tensorboard_scalars/all_scalars_long.csv"
    echo "FINAL_SCALARS=${artifact_dir}/tensorboard_scalars/final_scalar_values.csv"
  } | tee "${manifest}" >/dev/null

  cp -av "${manifest}" "${artifact_dir}/manifest.txt" 2>/dev/null || true

  echo "MANIFEST=${manifest}" | tee -a "${SUMMARY_FILE}"
  echo "ARTIFACT_DIR=${artifact_dir}" | tee -a "${SUMMARY_FILE}"
  echo "BEST_CKPT=${run_dir}/checkpoints/best_agent.pt" | tee -a "${SUMMARY_FILE}"
}

run_one() {
  local model="$1"
  local envs="$2"

  local start_time
  start_time="$(date --iso-8601=seconds)"

  local log="tmp/model_family_runs/logs/train_${model}_${ITERATIONS}iter_${envs}env_${RUN_STAMP}.log"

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

  local latest_run
  latest_run="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 2 -type d -name '*_ppo_torch' \
    -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

  echo "[HiSAF] END MODEL_TYPE=${model} STATUS=${status}" | tee -a "${SUMMARY_FILE}"
  echo "RUN_DIR=${latest_run}" | tee -a "${SUMMARY_FILE}"

  if [ -n "${latest_run}" ] && [ -d "${latest_run}" ]; then
    save_artifacts "${model}" "${envs}" "${ITERATIONS}" "${latest_run}" "${log}" "${status}" "${start_time}" "${end_time}"
  fi

  if [ "${status}" -ne 0 ]; then
    echo "[ERROR] Training failed for MODEL_TYPE=${model}, stopping sequence." | tee -a "${SUMMARY_FILE}"
    exit "${status}"
  fi
}

run_one gru "${GRU_ENVS}"
run_one lstm "${LSTM_ENVS}"
run_one temporal_transformer "${TEMPORAL_TRANSFORMER_ENVS}"

echo | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"
echo "[DONE] Three-model temporal training complete" | tee -a "${SUMMARY_FILE}"
echo "SUMMARY_FILE=${SUMMARY_FILE}" | tee -a "${SUMMARY_FILE}"
echo "============================================================" | tee -a "${SUMMARY_FILE}"

find tmp/model_family_runs/artifacts -maxdepth 3 -type f -name "manifest.txt" -print | sort | tee -a "${SUMMARY_FILE}"
