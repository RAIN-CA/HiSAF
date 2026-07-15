#!/usr/bin/env bash
set -euo pipefail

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

MODEL_REGISTRY="${SWEEP_DIR}/eval_registry.csv"
MODEL_LABELS_FILE="${SWEEP_DIR}/eval_labels.txt"
SUITE_ROOT="${SUITE_ROOT:-${SWEEP_DIR}/eval_suite_original}"

echo "============================================================"
echo "[HiSAF] eval_hparam_sweep"
echo "SWEEP_NAME=${SWEEP_NAME}"
echo "SWEEP_DIR=${SWEEP_DIR}"
echo "TASK=${TASK}"
echo "SCENARIOS=${SCENARIOS}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "STEPS=${STEPS}"
echo "ROUNDS=${ROUNDS}"
echo "MODEL_REGISTRY=${MODEL_REGISTRY}"
echo "MODEL_LABELS_FILE=${MODEL_LABELS_FILE}"
echo "SUITE_ROOT=${SUITE_ROOT}"
echo "============================================================"

python scripts/hisaf/prepare_hparam_sweep_eval_registry.py \
  --sweep-dir "${SWEEP_DIR}" \
  --out-registry "${MODEL_REGISTRY}" \
  --out-labels "${MODEL_LABELS_FILE}"

MODEL_LABELS="$(cat "${MODEL_LABELS_FILE}")"

if [ "${FORCE}" = "1" ]; then
  FORCE_FLAG="--force"
else
  FORCE_FLAG=""
fi

MODEL_REGISTRY="${MODEL_REGISTRY}" \
MODEL_LABELS="${MODEL_LABELS}" \
TASK="${TASK}" \
SCENARIOS="${SCENARIOS}" \
MODEL_TYPE="temporal_predictive_lstm_configurable" \
NUM_ENVS="${NUM_ENVS}" \
STEPS="${STEPS}" \
ROUNDS="${ROUNDS}" \
SEED_BASE="${SEED_BASE}" \
SUITE_ROOT="${SUITE_ROOT}" \
bash eval_checkpoint_suite.sh ${FORCE_FLAG}

python scripts/hisaf/summarize_hparam_sweep_eval.py \
  --suite-dir "${SUITE_ROOT}" \
  --sweep-manifest "${SWEEP_DIR}/manifest.csv"

echo "============================================================"
echo "[OK] hparam eval completed"
echo "Best summary:"
echo "  ${SUITE_ROOT}/hparam_best_summary.md"
echo "Aggregate:"
echo "  ${SUITE_ROOT}/aggregate_summary.csv"
echo "Per scenario:"
echo "  ${SUITE_ROOT}/per_scenario_summary.csv"
echo "Raw:"
echo "  ${SUITE_ROOT}/raw_eval_results.csv"
echo "============================================================"

cat "${SUITE_ROOT}/hparam_best_summary.md"
