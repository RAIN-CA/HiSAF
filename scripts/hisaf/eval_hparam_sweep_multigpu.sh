#!/usr/bin/env bash
# HiSAF hparam sweep multi-GPU evaluation launcher (v2)
#
# Same live-monitoring style as scripts/hisaf/run_hparam_sweep_multigpu.sh:
#   - Live status table printed to the main terminal every MONITOR_INTERVAL_SEC
#     seconds (visible directly in tmux, no need to tail shard logs by hand).
#   - Stall detection: if a running shard's log stops growing for longer than
#     STALL_THRESHOLD_SEC, it is flagged with [!!STALL!!] in the status table.
#   - Still writes the same shard .done / .failed markers as before, so
#     RESUME=1 behaves the same way.
#
# Usage: same env vars as before, plus two new optional ones:
#   MONITOR_INTERVAL_SEC=60 STALL_THRESHOLD_SEC=900 bash scripts/hisaf/eval_hparam_sweep_multigpu.sh

set -uo pipefail

cd "$(dirname "$0")/../.."

SWEEP_NAME="${SWEEP_NAME:-hparam_temporal_h1}"
SWEEP_DIR="${SWEEP_DIR:-outputs/hparam_sweeps/${SWEEP_NAME}}"

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,7,8}"

NUM_ENVS="${NUM_ENVS:-512}"
STEPS="${STEPS:-1000}"
ROUNDS="${ROUNDS:-3}"
SEED_BASE="${SEED_BASE:-42}"
FORCE="${FORCE:-1}"

GPUS="${GPUS:-0,1,2,3,4}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-1}"
MONITOR_INTERVAL_SEC="${MONITOR_INTERVAL_SEC:-60}"
STALL_THRESHOLD_SEC="${STALL_THRESHOLD_SEC:-900}"

MODEL_REGISTRY="${SWEEP_DIR}/eval_registry.csv"
MODEL_LABELS_FILE="${SWEEP_DIR}/eval_labels.txt"

SUITE_ROOT="${SUITE_ROOT:-${SWEEP_DIR}/eval_suite_original_multigpu}"
SHARD_ROOT="${SUITE_ROOT}/shards"
SHARD_LOG_DIR="${SUITE_ROOT}/shard_logs"
MERGE_LOG="${SUITE_ROOT}/merge.log"

mkdir -p "${SUITE_ROOT}" "${SHARD_ROOT}" "${SHARD_LOG_DIR}"

echo "============================================================"
echo "[HiSAF] eval_hparam_sweep_multigpu shard mode (v2)"
echo "SWEEP_NAME=${SWEEP_NAME}"
echo "SWEEP_DIR=${SWEEP_DIR}"
echo "TASK=${TASK}"
echo "SCENARIOS=${SCENARIOS}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "STEPS=${STEPS}"
echo "ROUNDS=${ROUNDS}"
echo "SEED_BASE=${SEED_BASE}"
echo "GPUS=${GPUS}"
echo "DRY_RUN=${DRY_RUN}"
echo "RESUME=${RESUME}"
echo "MONITOR_INTERVAL_SEC=${MONITOR_INTERVAL_SEC}"
echo "STALL_THRESHOLD_SEC=${STALL_THRESHOLD_SEC}"
echo "MODEL_REGISTRY=${MODEL_REGISTRY}"
echo "MODEL_LABELS_FILE=${MODEL_LABELS_FILE}"
echo "SUITE_ROOT=${SUITE_ROOT}"
echo "SHARD_ROOT=${SHARD_ROOT}"
echo "SHARD_LOG_DIR=${SHARD_LOG_DIR}"
echo "============================================================"

python scripts/hisaf/prepare_hparam_sweep_eval_registry.py \
  --sweep-dir "${SWEEP_DIR}" \
  --out-registry "${MODEL_REGISTRY}" \
  --out-labels "${MODEL_LABELS_FILE}"

MODEL_LABELS="$(cat "${MODEL_LABELS_FILE}")"

if [ -z "${MODEL_LABELS}" ]; then
  echo "[ERROR] empty model labels"
  exit 1
fi

IFS=',' read -ra LABEL_ARRAY <<< "${MODEL_LABELS}"
IFS=',' read -ra GPU_ARRAY <<< "${GPUS}"

echo "============================================================"
echo "[HiSAF] labels"
printf '  %s\n' "${LABEL_ARRAY[@]}"
echo "============================================================"

if [ "${#GPU_ARRAY[@]}" -eq 0 ]; then
  echo "[ERROR] empty GPUS"
  exit 1
fi

SHARD_NAMES=()
SHARD_GPUS=()
SHARD_LABELS_CSV=()

run_shard() {
  local shard_idx="$1"
  local gpu="$2"
  shift 2
  local labels=("$@")

  if [ "${#labels[@]}" -eq 0 ]; then
    echo "[SKIP] shard=${shard_idx} gpu=${gpu} no labels"
    return 0
  fi

  local labels_csv
  labels_csv="$(IFS=','; echo "${labels[*]}")"

  local shard_name="gpu${gpu}_shard${shard_idx}"
  local shard_suite="${SHARD_ROOT}/${shard_name}"
  local done_file="${shard_suite}/.done"
  local fail_file="${shard_suite}/.failed"
  local log_file="${SHARD_LOG_DIR}/${shard_name}.log"

  mkdir -p "${shard_suite}"

  SHARD_NAMES+=("${shard_name}")
  SHARD_GPUS+=("${gpu}")
  SHARD_LABELS_CSV+=("${labels_csv}")

  if [ "${RESUME}" = "1" ] && [ -f "${done_file}" ]; then
    echo "[SKIP] shard already done: gpu=${gpu} shard=${shard_idx} labels=${labels_csv}"
    return 0
  fi

  rm -f "${fail_file}"

  echo "------------------------------------------------------------"
  echo "[LAUNCH EVAL] gpu=${gpu} shard=${shard_idx}"
  echo "labels=${labels_csv}"
  echo "suite=${shard_suite}"
  echo "log=${log_file}"
  echo "------------------------------------------------------------"

  if [ "${DRY_RUN}" = "1" ]; then
    echo "[DRY_RUN] CUDA_VISIBLE_DEVICES=${gpu} MODEL_LABELS=${labels_csv} SUITE_ROOT=${shard_suite} bash eval_checkpoint_suite.sh full"
    return 0
  fi

  (
    set +e
    echo "============================================================"
    echo "GPU=${gpu}"
    echo "SHARD=${shard_idx}"
    echo "LABELS=${labels_csv}"
    echo "START=$(date -Is)"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    MODEL_REGISTRY="${MODEL_REGISTRY}" \
    MODEL_LABELS="${labels_csv}" \
    BASELINE_LABEL="${labels[0]}" \
    TASK="${TASK}" \
    SCENARIOS="${SCENARIOS}" \
    MODEL_TYPE="temporal_predictive_lstm_configurable" \
    NUM_ENVS="${NUM_ENVS}" \
    EVAL_STEPS="${STEPS}" \
    ROUNDS="${ROUNDS}" \
    SEED_BASE="${SEED_BASE}" \
    FORCE_EVAL="${FORCE}" \
    SUITE_ROOT="${shard_suite}" \
    bash eval_checkpoint_suite.sh full

    code="$?"
    echo "============================================================"
    echo "END=$(date -Is)"
    echo "EXIT_CODE=${code}"
    echo "============================================================"

    if [ "${code}" -eq 0 ]; then
      touch "${done_file}"
      rm -f "${fail_file}"
    else
      echo "${code}" > "${fail_file}"
    fi

    exit "${code}"
  ) > "${log_file}" 2>&1 &
}

pids=()

for gpu_i in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[$gpu_i]}"
  shard_labels=()

  for label_i in "${!LABEL_ARRAY[@]}"; do
    if [ $(( label_i % ${#GPU_ARRAY[@]} )) -eq "${gpu_i}" ]; then
      label="$(echo "${LABEL_ARRAY[$label_i]}" | xargs)"
      [ -n "${label}" ] && shard_labels+=("${label}")
    fi
  done

  run_shard "${gpu_i}" "${gpu}" "${shard_labels[@]}"

  if [ "${DRY_RUN}" != "1" ] && [ "${#shard_labels[@]}" -gt 0 ]; then
    pids+=("$!")
  fi

  sleep 5
done

if [ "${DRY_RUN}" = "1" ]; then
  echo "[DRY_RUN] skip wait and merge"
  exit 0
fi

declare -A LAST_LINE_COUNT
declare -A LAST_GROWTH_TS

monitor_tick() {
  local now
  now=$(date +%s)
  local done_count=0 failed_count=0 running_count=0
  echo ""
  echo "===== eval status @ $(date -Iseconds) ====="
  local i
  for i in "${!SHARD_NAMES[@]}"; do
    local shard_name="${SHARD_NAMES[$i]}"
    local gpu="${SHARD_GPUS[$i]}"
    local labels_csv="${SHARD_LABELS_CSV[$i]}"
    local shard_suite="${SHARD_ROOT}/${shard_name}"
    local done_file="${shard_suite}/.done"
    local fail_file="${shard_suite}/.failed"
    local log_file="${SHARD_LOG_DIR}/${shard_name}.log"

    if [ -f "${done_file}" ]; then
      done_count=$((done_count + 1))
      continue
    fi
    if [ -f "${fail_file}" ]; then
      failed_count=$((failed_count + 1))
      echo "  [FAILED]  ${shard_name}  gpu=${gpu}  labels=${labels_csv}  (see ${log_file})"
      continue
    fi

    running_count=$((running_count + 1))
    local lines=0
    [ -f "${log_file}" ] && lines=$(wc -l < "${log_file}" 2>/dev/null || echo 0)
    local prev="${LAST_LINE_COUNT[$shard_name]:-0}"
    if [ "${lines}" -gt "${prev}" ]; then
      LAST_GROWTH_TS[$shard_name]=$now
    fi
    LAST_LINE_COUNT[$shard_name]=$lines
    local last_growth="${LAST_GROWTH_TS[$shard_name]:-$now}"
    local stall_sec=$((now - last_growth))
    local flag=""
    if [ "${stall_sec}" -ge "${STALL_THRESHOLD_SEC}" ]; then
      flag="  [!!STALL ${stall_sec}s no log growth!!]"
    fi
    echo "  [RUNNING] ${shard_name}  gpu=${gpu}  labels=${labels_csv}  log_lines=${lines}${flag}"
  done
  local total="${#SHARD_NAMES[@]}"
  local pending=$((total - done_count - failed_count - running_count))
  echo "----------------------------------------------------------"
  echo "  done=${done_count}  failed=${failed_count}  running=${running_count}  pending=${pending}  /  total=${total}"
  echo "============================================================"
}

echo "============================================================"
echo "[WAIT] eval shards: ${pids[*]}"
echo "============================================================"

while :; do
  monitor_tick
  alive=0
  for pid in "${pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      alive=1
      break
    fi
  done
  if [ "${alive}" -eq 0 ]; then
    break
  fi
  sleep "${MONITOR_INTERVAL_SEC}"
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done

monitor_tick

if [ "${failed}" -ne 0 ]; then
  echo "[ERROR] at least one eval shard failed. Check ${SHARD_LOG_DIR}/*.log" >&2
  exit 1
fi

echo "============================================================"
echo "[MERGE] shard outputs"
echo "============================================================" | tee "${MERGE_LOG}"

python - <<'PY' "${SUITE_ROOT}" "${SWEEP_DIR}/manifest.csv" | tee -a "${MERGE_LOG}"
from __future__ import annotations

import csv
import sys
from pathlib import Path

suite_root = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
shard_root = suite_root / "shards"

def merge_csv(name: str):
    out = suite_root / name
    shard_files = sorted(shard_root.glob(f"*/{name}"))
    if not shard_files:
        print(f"[WARN] no shard csv for {name}")
        return

    header = None
    rows = []

    for p in shard_files:
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            if header is None:
                header = reader.fieldnames or []
            for row in reader:
                rows.append(row)

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] merged {name}: {len(rows)} rows -> {out}")

for name in [
    "raw_eval_results.csv",
    "per_scenario_summary.csv",
    "aggregate_summary.csv",
    "eval_suite_manifest.csv",
]:
    merge_csv(name)

run_config = suite_root / "run_config.txt"
with run_config.open("w") as f:
    f.write(f"suite_root={suite_root}\n")
    f.write(f"shard_root={shard_root}\n")
    f.write(f"sweep_manifest={manifest_path}\n")
    f.write("\n# shard configs\n")
    for p in sorted(shard_root.glob("*/run_config.txt")):
        f.write(f"\n## {p.parent.name}\n")
        f.write(p.read_text(errors="ignore"))
        f.write("\n")

print(f"[OK] wrote {run_config}")
PY

python scripts/hisaf/summarize_hparam_sweep_eval.py \
  --suite-dir "${SUITE_ROOT}" \
  --sweep-manifest "${SWEEP_DIR}/manifest.csv"

echo "============================================================"
echo "[OK] multigpu hparam eval completed"
echo "Best summary:"
echo "  ${SUITE_ROOT}/hparam_best_summary.md"
echo "Aggregate:"
echo "  ${SUITE_ROOT}/aggregate_summary.csv"
echo "Per scenario:"
echo "  ${SUITE_ROOT}/per_scenario_summary.csv"
echo "Raw:"
echo "  ${SUITE_ROOT}/raw_eval_results.csv"
echo "Shard logs:"
echo "  ${SHARD_LOG_DIR}/*.log"
echo "============================================================"

cat "${SUITE_ROOT}/hparam_best_summary.md"
