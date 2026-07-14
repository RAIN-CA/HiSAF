#!/usr/bin/env bash
# HiSAF hparam sweep multi-GPU launcher (v2)
#
# Improvements over v1:
#   - Live status table printed to the main terminal every MONITOR_INTERVAL_SEC
#     seconds (visible directly in tmux, no need to tail worker/run logs by hand).
#   - Per-run ".running" marker file records which GPU is currently on it.
#   - Stall detection: if a running run's log file stops growing for longer than
#     STALL_THRESHOLD_SEC, it is flagged with [!!STALL!!] in the status table.
#     This does NOT kill the run automatically -- it only warns, so you can decide.
#   - Still writes the same status/*.done and status/*.failed markers as v1, so
#     RESUME=1 behaves the same way.
#
# Usage (same env vars as before, plus two new optional ones):
#   SWEEP_DIR=outputs/hparam_sweeps/hparam_temporal_h1 \
#   GPUS=0,1,2,3,4 \
#   RESUME=1 \
#   MONITOR_INTERVAL_SEC=120 \
#   STALL_THRESHOLD_SEC=1800 \
#   bash scripts/hisaf/run_hparam_sweep_multigpu.sh

set -uo pipefail

SWEEP_DIR="${SWEEP_DIR:?must set SWEEP_DIR, e.g. outputs/hparam_sweeps/hparam_temporal_h1}"
GPUS="${GPUS:?must set GPUS, e.g. 0,1,2,3,4}"
RESUME="${RESUME:-0}"
MONITOR_INTERVAL_SEC="${MONITOR_INTERVAL_SEC:-120}"
STALL_THRESHOLD_SEC="${STALL_THRESHOLD_SEC:-1800}"

MANIFEST="${SWEEP_DIR}/manifest.csv"
LOG_DIR="${SWEEP_DIR}/logs"
WORKER_LOG_DIR="${SWEEP_DIR}/worker_logs"
STATUS_DIR="${SWEEP_DIR}/status"

if [ ! -f "$MANIFEST" ]; then
  echo "[ERROR] manifest not found: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$WORKER_LOG_DIR" "$STATUS_DIR"

IFS=',' read -ra GPU_ARR <<< "$GPUS"
NUM_GPUS=${#GPU_ARR[@]}

RUN_NAMES=()
CONFIG_PATHS=()
{
  read -r _header || true
  while IFS=',' read -r idx run_name config_path _rest; do
    [ -z "${run_name:-}" ] && continue
    RUN_NAMES+=("$run_name")
    CONFIG_PATHS+=("$config_path")
  done
} < "$MANIFEST"

NUM_RUNS=${#RUN_NAMES[@]}

echo "============================================================"
echo "[HiSAF] hparam sweep multi-GPU launcher (v2)"
echo "============================================================"
echo "SWEEP_DIR=$SWEEP_DIR"
echo "NUM_GPUS=$NUM_GPUS"
echo "NUM_RUNS=$NUM_RUNS"
echo "RESUME=$RESUME"
echo "MONITOR_INTERVAL_SEC=$MONITOR_INTERVAL_SEC"
echo "STALL_THRESHOLD_SEC=$STALL_THRESHOLD_SEC"
echo "workers: $NUM_GPUS"
echo "============================================================"

if [ "$NUM_RUNS" -eq 0 ]; then
  echo "[ERROR] manifest has 0 runs, nothing to do" >&2
  exit 1
fi

worker() {
  local worker_idx="$1"
  local gpu="${GPU_ARR[$worker_idx]}"
  local worker_log="${WORKER_LOG_DIR}/gpu${gpu}_worker${worker_idx}.log"

  {
    echo "[WORKER $worker_idx] gpu=$gpu started at $(date -Iseconds)"
    local i
    for ((i = worker_idx; i < NUM_RUNS; i += NUM_GPUS)); do
      local run_name="${RUN_NAMES[$i]}"
      local config_path="${CONFIG_PATHS[$i]}"
      local done_flag="${STATUS_DIR}/${run_name}.done"
      local failed_flag="${STATUS_DIR}/${run_name}.failed"
      local running_flag="${STATUS_DIR}/${run_name}.running"
      local run_log="${LOG_DIR}/${run_name}.log"

      if [ "$RESUME" = "1" ] && [ -f "$done_flag" ]; then
        echo "[WORKER $worker_idx] SKIP (already done) run=$run_name"
        continue
      fi

      rm -f "$failed_flag"
      echo "$gpu" > "$running_flag"
      echo "[WORKER $worker_idx] START run=$run_name gpu=$gpu config=$config_path at $(date -Iseconds)"

      if CUDA_VISIBLE_DEVICES="$gpu" EXPERIMENT_CONFIG="$config_path" bash train.sh stage_a > "$run_log" 2>&1; then
        rm -f "$running_flag"
        touch "$done_flag"
        echo "[WORKER $worker_idx] DONE run=$run_name at $(date -Iseconds)"
      else
        rm -f "$running_flag"
        touch "$failed_flag"
        echo "[WORKER $worker_idx] FAILED run=$run_name at $(date -Iseconds) (see $run_log)"
      fi
    done
    echo "[WORKER $worker_idx] all assigned runs finished at $(date -Iseconds)"
  } > "$worker_log" 2>&1
}

pids=()
for ((w = 0; w < NUM_GPUS; w++)); do
  worker "$w" &
  pids+=("$!")
  echo "[LAUNCH WORKER] worker=$w gpu=${GPU_ARR[$w]} pid=$!"
done

declare -A LAST_LINE_COUNT
declare -A LAST_GROWTH_TS

monitor_tick() {
  local now
  now=$(date +%s)
  local done_count=0 failed_count=0 running_count=0
  echo ""
  echo "===== sweep status @ $(date -Iseconds) ====="
  local run_name
  for run_name in "${RUN_NAMES[@]}"; do
    local run_log="${LOG_DIR}/${run_name}.log"
    local done_flag="${STATUS_DIR}/${run_name}.done"
    local failed_flag="${STATUS_DIR}/${run_name}.failed"
    local running_flag="${STATUS_DIR}/${run_name}.running"

    if [ -f "$done_flag" ]; then
      done_count=$((done_count + 1))
      continue
    fi
    if [ -f "$failed_flag" ]; then
      failed_count=$((failed_count + 1))
      echo "  [FAILED]  $run_name  (see ${LOG_DIR}/${run_name}.log)"
      continue
    fi
    if [ -f "$running_flag" ]; then
      running_count=$((running_count + 1))
      local gpu
      gpu=$(cat "$running_flag" 2>/dev/null || echo "?")
      local lines=0
      [ -f "$run_log" ] && lines=$(wc -l < "$run_log" 2>/dev/null || echo 0)
      local prev="${LAST_LINE_COUNT[$run_name]:-0}"
      if [ "$lines" -gt "$prev" ]; then
        LAST_GROWTH_TS[$run_name]=$now
      fi
      LAST_LINE_COUNT[$run_name]=$lines
      local last_growth="${LAST_GROWTH_TS[$run_name]:-$now}"
      local stall_sec=$((now - last_growth))
      local flag=""
      if [ "$stall_sec" -ge "$STALL_THRESHOLD_SEC" ]; then
        flag="  [!!STALL ${stall_sec}s no log growth!!]"
      fi
      echo "  [RUNNING] $run_name  gpu=$gpu  log_lines=$lines${flag}"
    fi
  done
  local pending=$((NUM_RUNS - done_count - failed_count - running_count))
  echo "----------------------------------------------------------"
  echo "  done=$done_count  failed=$failed_count  running=$running_count  pending=$pending  /  total=$NUM_RUNS"
  echo "============================================================"
}

while :; do
  monitor_tick
  alive=0
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      alive=1
      break
    fi
  done
  if [ "$alive" -eq 0 ]; then
    break
  fi
  sleep "$MONITOR_INTERVAL_SEC"
done

wait "${pids[@]}" 2>/dev/null
monitor_tick
echo "[ALL WORKERS FINISHED] $(date -Iseconds)"

FAILED_ANY=0
for run_name in "${RUN_NAMES[@]}"; do
  if [ -f "${STATUS_DIR}/${run_name}.failed" ]; then
    FAILED_ANY=1
  fi
done

exit "$FAILED_ANY"