#!/usr/bin/env bash
set -euo pipefail

export HISAF_METRICS_ENABLE="${HISAF_METRICS_ENABLE:-0}"
export HISAF_METRICS_CSV="${HISAF_METRICS_CSV:-0}"
export HISAF_METRICS_INTERVAL_STEPS="${HISAF_METRICS_INTERVAL_STEPS:-200}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

if [ -n "${EXPERIMENT_CONFIG:-}" ]; then
  eval "$(python scripts/hisaf/export_experiment_config.py "$EXPERIMENT_CONFIG" play)"
  export HISAF_EXPERIMENT_CONFIG_LOADED_PLAY=1
fi


# ============================================================
# HiSAF play validation entry
# ============================================================
# Fast usage:
#   bash play.sh                 # gui, default scenario 9, 4 envs
#   bash play.sh 9               # gui, scenario 9, 4 envs
#   bash play.sh 9 4             # gui, scenario 9, 4 envs
#   bash play.sh 9 4 test        # headless, scenario 9, 4 envs
#   bash play.sh 9 4 gui 5000    # gui, scenario 9, 4 envs, 5000 steps
#
# Optional wrapper:
#   ./play 9 4
#
# Positional arguments:
#   $1 = scenario id, direct env.force_scenario value
#   $2 = num_envs
#   $3 = mode: gui | test | headless
#   $4 = max_steps
#
# Environment overrides still work:
#   CHECKPOINT=/path/to/best_agent.pt bash play.sh 9 4
#   TASK=Isaac-... bash play.sh 9 4
# ============================================================

ARG1="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
ARG4="${4:-}"

DEFAULT_SCENARIO="${SCENARIO:-9}"
DEFAULT_NUM_ENVS="${NUM_ENVS:-4}"
MODE="gui"

is_uint() {
  [[ "${1:-}" =~ ^[0-9]+$ ]]
}

normalize_mode() {
  case "${1:-gui}" in
    test|headless|h|smoke)
      echo "test"
      ;;
    gui|vis|visual|v|"")
      echo "gui"
      ;;
    *)
      echo "__invalid__"
      ;;
  esac
}

SCENARIO="$DEFAULT_SCENARIO"
NUM_ENVS="$DEFAULT_NUM_ENVS"

if [ -n "$ARG1" ]; then
  case "$ARG1" in
    test|headless|h|smoke|gui|vis|visual|v)
      MODE="$(normalize_mode "$ARG1")"
      ;;
    *)
      if is_uint "$ARG1"; then
        SCENARIO="$ARG1"
      else
        echo "[HiSAF][ERROR] Invalid scenario argument: $ARG1"
        echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
        exit 1
      fi
      ;;
  esac
fi

if [ -n "$ARG2" ]; then
  case "$ARG2" in
    test|headless|h|smoke|gui|vis|visual|v)
      MODE="$(normalize_mode "$ARG2")"
      ;;
    *)
      if is_uint "$ARG2"; then
        NUM_ENVS="$ARG2"
      else
        echo "[HiSAF][ERROR] Invalid num_envs or mode argument: $ARG2"
        echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
        exit 1
      fi
      ;;
  esac
fi

if [ -n "$ARG3" ]; then
  if is_uint "$ARG3"; then
    MAX_STEPS="$ARG3"
  else
    MODE="$(normalize_mode "$ARG3")"
    if [ "$MODE" = "__invalid__" ]; then
      echo "[HiSAF][ERROR] Invalid mode argument: $ARG3"
      echo "Use: gui or test/headless"
      exit 1
    fi
  fi
fi

if [ -n "$ARG4" ]; then
  if is_uint "$ARG4"; then
    MAX_STEPS="$ARG4"
  else
    echo "[HiSAF][ERROR] Invalid max_steps argument: $ARG4"
    echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
    exit 1
  fi
fi

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0}"


if [ "$MODE" = "test" ]; then
  export HEADLESS="${HEADLESS:-1}"
  MAX_STEPS="${MAX_STEPS:-1200}"
else
  export HEADLESS="${HEADLESS:-0}"
  MAX_STEPS="${MAX_STEPS:-3000}"
fi

DEFAULT_CKPT="logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt"
CHECKPOINT="${HISAF_CHECKPOINT:-${CHECKPOINT:-$DEFAULT_CKPT}}"

# IsaacLab requires HEADLESS as 0/1.
case "${HEADLESS}" in
  1|true|TRUE|yes|YES|on|ON)
    export HEADLESS=1
    HEADLESS_ARGS=(--headless)
    ;;
  0|false|FALSE|no|NO|off|OFF|"")
    export HEADLESS=0
    HEADLESS_ARGS=()
    ;;
  *)
    echo "[HiSAF][WARN] Unknown HEADLESS=${HEADLESS}; normalizing to 0"
    export HEADLESS=0
    HEADLESS_ARGS=()
    ;;
esac

if [ ! -f "$CHECKPOINT" ] && [ "${HISAF_SKIP_CHECKPOINT_LOAD:-0}" != "1" ]; then
  echo "[HiSAF][ERROR] checkpoint not found:"
  echo "  $CHECKPOINT"
  echo
  echo "Recent checkpoints:"
  find logs/skrl/hisaf_go2_avoidance_direct -path "*/checkpoints/*.pt" -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 20 \
    | cut -d' ' -f2-
  exit 1
fi

# High-level policy model.
export HISAF_MODEL_TYPE="${HISAF_MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
export MODEL_TYPE="$HISAF_MODEL_TYPE"
export HISAF_CHECKPOINT="$CHECKPOINT"
export HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}"

# Play length.
export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

# Official low-level Go2 locomotion bridge.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Real policy validation by default.
export HISAF_SKIP_CHECKPOINT_LOAD="${HISAF_SKIP_CHECKPOINT_LOAD:-0}"
export HISAF_DEBUG_POLICY_COMMAND="${HISAF_DEBUG_POLICY_COMMAND:-0}"

# Clean visual validation by default.
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# Safe eval is optional and off by default.
export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"
export HISAF_SAFE_EVAL_MAX_VX="${HISAF_SAFE_EVAL_MAX_VX:-2.0}"
export HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}"
export HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.5}"

mkdir -p tmp/eval_logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/eval_logs/play_scene${SCENARIO}_scenario${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_headless${HEADLESS}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] play.sh validation"
echo "============================================================"
echo "MODE=$MODE"
echo "SCENARIO=$SCENARIO"
echo "SCENARIO=$SCENARIO"
echo "TASK=$TASK"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "HISAF_YAW_CONTROL_MODE=$HISAF_YAW_CONTROL_MODE"
echo "CHECKPOINT=$CHECKPOINT"
echo "HISAF_SAFE_EVAL_COMMAND=$HISAF_SAFE_EVAL_COMMAND"
echo "LOG=$LOG"
echo "============================================================"

exec "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/play.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCENARIO" \
  2>&1 | tee "$LOG"
