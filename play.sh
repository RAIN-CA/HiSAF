#!/usr/bin/env bash
set -euo pipefail

export HISAF_METRICS_ENABLE="${HISAF_METRICS_ENABLE:-0}"
export HISAF_METRICS_CSV="${HISAF_METRICS_CSV:-0}"
export HISAF_METRICS_INTERVAL_STEPS="${HISAF_METRICS_INTERVAL_STEPS:-200}"

cd /home/dion/workplace/HiSAF/hisaf

if [ -n "${EXPERIMENT_CONFIG:-}" ]; then
  eval "$(python scripts/hisaf/export_experiment_config.py "$EXPERIMENT_CONFIG" play)"
  export HISAF_EXPERIMENT_CONFIG_LOADED_PLAY=1
fi


# ============================================================
# HiSAF LSTM play validation entry
# ============================================================
# Minimal usage:
#   bash play.sh           # visual validation, default scene 4 / scenario 3
#   bash play.sh test      # headless smoke test, default scene 4 / scenario 3
#
# Scene selection:
#   bash play.sh 1         # visual scenario 0
#   bash play.sh 2         # visual scenario 1
#   bash play.sh 3         # visual scenario 2
#   bash play.sh 4         # visual scenario 3, dynamic obstacle
#
# Combined:
#   bash play.sh 4 test    # headless smoke test on scenario 3
#   bash play.sh 4 gui     # visual validation on scenario 3
#
# Optional overrides:
#   NUM_ENVS=8 bash play.sh
#   MAX_STEPS=5000 bash play.sh 4
#   CHECKPOINT=/path/to/best_agent.pt bash play.sh
# ============================================================

ARG1="${1:-}"
ARG2="${2:-}"

DEFAULT_SCENE_ID="4"
MODE="gui"

# Accept short mode-only commands:
#   bash play.sh test
#   bash play.sh headless
#   bash play.sh gui
case "$ARG1" in
  test|headless|h|smoke)
    SCENE_ID="$DEFAULT_SCENE_ID"
    MODE="test"
    ;;
  gui|vis|visual|v)
    SCENE_ID="$DEFAULT_SCENE_ID"
    MODE="gui"
    ;;
  "")
    SCENE_ID="$DEFAULT_SCENE_ID"
    MODE="gui"
    ;;
  *)
    SCENE_ID="$ARG1"
    case "$ARG2" in
      test|headless|h|smoke)
        MODE="test"
        ;;
      gui|vis|visual|v|"")
        MODE="gui"
        ;;
      *)
        echo "[HiSAF][ERROR] Unknown play mode: $ARG2"
        echo "Use: test/headless/h/smoke or gui/vis/visual/v"
        exit 1
        ;;
    esac
    ;;
esac

case "$SCENE_ID" in
  1) SCENARIO=0 ;;
  2) SCENARIO=1 ;;
  3) SCENARIO=2 ;;
  4) SCENARIO=3 ;;
  0) SCENARIO=0 ;;
  *)
    echo "[HiSAF][ERROR] Unknown play scene id: $SCENE_ID"
    echo
    echo "Usage:"
    echo "  bash play.sh          # visual scenario 3"
    echo "  bash play.sh test     # headless scenario 3"
    echo "  bash play.sh 1        # visual scenario 0"
    echo "  bash play.sh 4 test   # headless scenario 3"
    exit 1
    ;;
esac

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
NUM_ENVS="${NUM_ENVS:-4}"

if [ "$MODE" = "test" ]; then
  export HEADLESS="${HEADLESS:-1}"
  MAX_STEPS="${MAX_STEPS:-1200}"
else
  export HEADLESS="${HEADLESS:-0}"
  MAX_STEPS="${MAX_STEPS:-3000}"
fi

DEFAULT_CKPT="logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt"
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
LOG="tmp/eval_logs/play_scene${SCENE_ID}_scenario${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_headless${HEADLESS}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] play.sh validation"
echo "============================================================"
echo "MODE=$MODE"
echo "SCENE_ID=$SCENE_ID"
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

exec /isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCENARIO" \
  2>&1 | tee "$LOG"
