#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

NUM_ENVS="${NUM_ENVS:-64}"
EVAL_STEPS="${EVAL_STEPS:-300}"
ROUNDS="${ROUNDS:-1}"
FORCE_EVAL="${FORCE_EVAL:-1}"
EXP2_MODE="${EXP2_MODE:-smoke}"

for SCENARIO in 11 12 13 14; do
  echo "============================================================"
  echo "[Exp2][Smoke] scenario=${SCENARIO}"
  echo "============================================================"

  SCENARIOS="${SCENARIO}" \
  NUM_ENVS="${NUM_ENVS}" \
  EVAL_STEPS="${EVAL_STEPS}" \
  ROUNDS="${ROUNDS}" \
  FORCE_EVAL="${FORCE_EVAL}" \
  EXP2_MODE="${EXP2_MODE}" \
  SUITE_ROOT="outputs/eval_suites/suite_$(date +%Y%m%d_%H%M%S)_exp2_smoke_scenario${SCENARIO}" \
  bash scripts/hisaf/run_exp2_dynamic_transfer.sh
done
