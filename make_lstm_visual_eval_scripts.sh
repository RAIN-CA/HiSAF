#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

mkdir -p tmp/eval_logs

cat > play_lstm_visual_eval.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# HiSAF LSTM visual evaluation script
# ============================================================
# Default: visual mode, HEADLESS=0.
#
# Usage:
#   bash play_lstm_visual_eval.sh
#   SCENARIO=1 NUM_ENVS=1 MAX_STEPS=3000 bash play_lstm_visual_eval.sh
#   SAFE_EVAL=1 bash play_lstm_visual_eval.sh
#
# Important:
#   This script is for qualitative visual inspection.
#   Use headless eval scripts for batch metrics.
# ============================================================

SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-2000}"

MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm}"
CHECKPOINT="${CHECKPOINT:-/home/dion/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-06-26_05-05-12_ppo_torch_official_bridge_3x3x3_lstm_2ms_8000iter_2048env/checkpoints/best_agent.pt}"

# Visual mode by default.
export HEADLESS="${HEADLESS:-0}"

# Model / checkpoint.
export HISAF_MODEL_TYPE="$MODEL_TYPE"
export HISAF_CHECKPOINT="$CHECKPOINT"

# Play length.
export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

# Official Go2 locomotion bridge settings.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Normal evaluation: no forced policy/debug command.
export HISAF_SKIP_CHECKPOINT_LOAD="${HISAF_SKIP_CHECKPOINT_LOAD:-0}"
export HISAF_DEBUG_POLICY_COMMAND="${HISAF_DEBUG_POLICY_COMMAND:-0}"

# Debug print defaults: off for visual check.
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# Optional safe eval command clamp.
# Set SAFE_EVAL=1 or HISAF_SAFE_EVAL_COMMAND=1 to enable.
if [ "${SAFE_EVAL:-0}" = "1" ]; then
  export HISAF_SAFE_EVAL_COMMAND=1
else
  export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"
fi
export HISAF_SAFE_EVAL_MAX_VX="${HISAF_SAFE_EVAL_MAX_VX:-2.0}"
export HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}"
export HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/eval_logs/lstm_visual_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_safe${HISAF_SAFE_EVAL_COMMAND}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] LSTM visual evaluation"
echo "============================================================"
echo "SCENARIO=$SCENARIO"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "CHECKPOINT=$HISAF_CHECKPOINT"
echo "HISAF_SAFE_EVAL_COMMAND=$HISAF_SAFE_EVAL_COMMAND"
echo "HISAF_SAFE_EVAL_MAX_VX=$HISAF_SAFE_EVAL_MAX_VX"
echo "HISAF_SAFE_EVAL_MAX_VY=$HISAF_SAFE_EVAL_MAX_VY"
echo "HISAF_SAFE_EVAL_MAX_WZ=$HISAF_SAFE_EVAL_MAX_WZ"
echo "LOG=$LOG"
echo "============================================================"

bash play.sh "$SCENARIO" "$NUM_ENVS" 2>&1 | tee "$LOG"
PLAY

chmod +x play_lstm_visual_eval.sh

cat > play_lstm_visual_eval_safe.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Convenience wrapper for visual safe evaluation.
# Defaults still visual, HEADLESS=0.

SAFE_EVAL=1 \
HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}" \
HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.8}" \
bash play_lstm_visual_eval.sh
PLAY

chmod +x play_lstm_visual_eval_safe.sh

cat > play_lstm_headless_eval.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Headless batch evaluation wrapper.
# Usage:
#   SCENARIO=0 NUM_ENVS=4 MAX_STEPS=2000 bash play_lstm_headless_eval.sh

HEADLESS=1 \
bash play_lstm_visual_eval.sh
PLAY

chmod +x play_lstm_headless_eval.sh

echo
echo "[OK] Created:"
ls -lh play_lstm_visual_eval.sh play_lstm_visual_eval_safe.sh play_lstm_headless_eval.sh

echo
echo "Run visual normal eval:"
echo "  bash play_lstm_visual_eval.sh"
echo
echo "Run visual safe eval:"
echo "  bash play_lstm_visual_eval_safe.sh"
echo
echo "Run headless batch eval:"
echo "  SCENARIO=0 NUM_ENVS=4 MAX_STEPS=2000 bash play_lstm_headless_eval.sh"
