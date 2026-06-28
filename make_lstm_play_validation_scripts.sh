#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/eval_logs

cat > play_lstm_validate_one.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# HiSAF LSTM play validation: single validation run
# ============================================================
# Default: visual mode, HEADLESS=0.
#
# Usage examples:
#   bash play_lstm_validate_one.sh
#   SCENARIO=1 NUM_ENVS=1 MAX_STEPS=3000 bash play_lstm_validate_one.sh
#   HEADLESS=1 SCENARIO=2 NUM_ENVS=8 MAX_STEPS=2000 bash play_lstm_validate_one.sh
#   SAFE_EVAL=1 SCENARIO=0 bash play_lstm_validate_one.sh
# ============================================================

SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-3000}"
SAFE_EVAL="${SAFE_EVAL:-0}"

# Visual by default. Set HEADLESS=1 for batch validation.
export HEADLESS="${HEADLESS:-0}"

# Trained LSTM policy.
export HISAF_MODEL_TYPE="${HISAF_MODEL_TYPE:-temporal_predictive_lstm}"
export HISAF_CHECKPOINT="${HISAF_CHECKPOINT:-/home/dion/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-06-26_05-05-12_ppo_torch_official_bridge_3x3x3_lstm_2ms_8000iter_2048env/checkpoints/best_agent.pt}"

# Play loop.
export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

# Official low-level Go2 bridge.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Real policy validation: no random weights, no forced debug command.
export HISAF_SKIP_CHECKPOINT_LOAD=0
export HISAF_DEBUG_POLICY_COMMAND=0

# Clean validation logs by default.
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# Optional safe evaluation clamp.
if [ "$SAFE_EVAL" = "1" ]; then
  export HISAF_SAFE_EVAL_COMMAND=1
else
  export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"
fi
export HISAF_SAFE_EVAL_MAX_VX="${HISAF_SAFE_EVAL_MAX_VX:-2.0}"
export HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}"
export HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/eval_logs/play_validate_lstm_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_headless${HEADLESS}_safe${HISAF_SAFE_EVAL_COMMAND}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] LSTM play validation"
echo "============================================================"
echo "SCENARIO=$SCENARIO"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "SAFE_EVAL=$SAFE_EVAL"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "HISAF_CHECKPOINT=$HISAF_CHECKPOINT"
echo "HISAF_SAFE_EVAL_COMMAND=$HISAF_SAFE_EVAL_COMMAND"
echo "LOG=$LOG"
echo "============================================================"

bash play.sh "$SCENARIO" "$NUM_ENVS" 2>&1 | tee "$LOG"
PLAY

chmod +x play_lstm_validate_one.sh

cat > play_lstm_validate_visual.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Visual play validation set
# ============================================================
# Default scenario list:
#   0 1 2 3
#
# This is not "training scenario visualization"; this is play-time validation.
# It sequentially launches visual play for each scenario.
# ============================================================

SCENARIOS="${SCENARIOS:-0 1 2 3}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-3000}"
SAFE_EVAL="${SAFE_EVAL:-0}"

export HEADLESS=0

for SC in $SCENARIOS; do
  echo
  echo "============================================================"
  echo "[HiSAF] Visual play validation scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" SAFE_EVAL="$SAFE_EVAL" \
    bash play_lstm_validate_one.sh
done
PLAY

chmod +x play_lstm_validate_visual.sh

cat > play_lstm_validate_headless.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Headless play validation set
# ============================================================
# Use this for faster batch sanity checks.
# ============================================================

SCENARIOS="${SCENARIOS:-0 1 2 3}"
NUM_ENVS="${NUM_ENVS:-8}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAFE_EVAL="${SAFE_EVAL:-0}"

export HEADLESS=1

for SC in $SCENARIOS; do
  echo
  echo "============================================================"
  echo "[HiSAF] Headless play validation scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" SAFE_EVAL="$SAFE_EVAL" \
    bash play_lstm_validate_one.sh
done
PLAY

chmod +x play_lstm_validate_headless.sh

cat > play_lstm_validate_safe_visual.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Visual validation with safe command clamp enabled.

SAFE_EVAL=1 \
bash play_lstm_validate_visual.sh
PLAY

chmod +x play_lstm_validate_safe_visual.sh

echo "[OK] Created validation scripts:"
ls -lh \
  play_lstm_validate_one.sh \
  play_lstm_validate_visual.sh \
  play_lstm_validate_headless.sh \
  play_lstm_validate_safe_visual.sh
