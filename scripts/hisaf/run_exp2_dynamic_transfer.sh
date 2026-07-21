#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

EXP2_MODE="${EXP2_MODE:-high}"
EXP2_STAMP="$(date +%Y%m%d_%H%M%S)"

export TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0}"
export MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
export MODEL_LABELS="${MODEL_LABELS:-final8000}"
export BASELINE_LABEL="${BASELINE_LABEL:-final8000}"
export SCENARIOS="${SCENARIOS:-11,12,13,14}"
export NUM_ENVS="${NUM_ENVS:-2048}"
export EVAL_STEPS="${EVAL_STEPS:-1000}"
export ROUNDS="${ROUNDS:-5}"
export FORCE_EVAL="${FORCE_EVAL:-1}"
export SUITE_ROOT="${SUITE_ROOT:-outputs/eval_suites/suite_${EXP2_STAMP}_exp2_dynamic_transfer}"

export SUCCESS_IGNORE_OUT_OF_ROAD="${SUCCESS_IGNORE_OUT_OF_ROAD:-0}"
export SUCCESS_ROAD_TOLERANCE_M="${SUCCESS_ROAD_TOLERANCE_M:-0.0}"
export HARD_ROAD_TOLERANCE_M="${HARD_ROAD_TOLERANCE_M:-0.0}"
export HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION:-0}"
export HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD:-0}"

echo "============================================================"
echo "[Exp2] DynamicTransfer zero-shot evaluation"
echo "EXP2_MODE=$EXP2_MODE"
echo "TASK=$TASK"
echo "MODEL_TYPE=$MODEL_TYPE"
echo "MODEL_LABELS=$MODEL_LABELS"
echo "BASELINE_LABEL=$BASELINE_LABEL"
echo "SCENARIOS=$SCENARIOS"
echo "NUM_ENVS=$NUM_ENVS"
echo "EVAL_STEPS=$EVAL_STEPS"
echo "ROUNDS=$ROUNDS"
echo "FORCE_EVAL=$FORCE_EVAL"
echo "SUITE_ROOT=$SUITE_ROOT"
echo "============================================================"

bash eval_checkpoint_suite.sh "$EXP2_MODE"

echo "============================================================"
echo "[OK] Exp. 2 finished"
echo "Suite:"
echo "  $SUITE_ROOT"
echo "Report:"
echo "  $SUITE_ROOT/comparison_report.md"
echo "Aggregate:"
echo "  $SUITE_ROOT/aggregate_summary.csv"
echo "Per-scenario:"
echo "  $SUITE_ROOT/per_scenario_summary.csv"
echo "============================================================"
