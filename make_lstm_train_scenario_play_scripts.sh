#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

mkdir -p tmp/eval_logs

cat > play_lstm_train_scenario_visual.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Play LSTM on Stage-A training scenarios
# ============================================================
# This model was trained with stage_a:
#   STAGE_A_SCENARIOS=0,1,2
#
# Default is visual mode:
#   HEADLESS=0
#
# Usage:
#   bash play_lstm_train_scenario_visual.sh
#   SCENARIO=1 bash play_lstm_train_scenario_visual.sh
#   MAX_STEPS=3000 bash play_lstm_train_scenario_visual.sh
# ============================================================

SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-3000}"

export HEADLESS="${HEADLESS:-0}"

export HISAF_MODEL_TYPE="${HISAF_MODEL_TYPE:-temporal_predictive_lstm}"
export HISAF_CHECKPOINT="${HISAF_CHECKPOINT:-/home/dion/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-06-26_05-05-12_ppo_torch_official_bridge_3x3x3_lstm_2ms_8000iter_2048env/checkpoints/best_agent.pt}"

export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

# Official locomotion bridge.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Normal policy play.
export HISAF_SKIP_CHECKPOINT_LOAD=0
export HISAF_DEBUG_POLICY_COMMAND=0

# Visual eval should be clean by default.
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# No safe clamp by default; this is the real trained policy behavior.
export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/eval_logs/lstm_train_scenario_visual_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] LSTM Stage-A training scenario visual play"
echo "============================================================"
echo "SCENARIO=$SCENARIO"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "HISAF_CHECKPOINT=$HISAF_CHECKPOINT"
echo "HISAF_SAFE_EVAL_COMMAND=$HISAF_SAFE_EVAL_COMMAND"
echo "LOG=$LOG"
echo "============================================================"

bash play.sh "$SCENARIO" "$NUM_ENVS" 2>&1 | tee "$LOG"
PLAY

chmod +x play_lstm_train_scenario_visual.sh

cat > play_lstm_train_scenarios_012_visual.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Sequential visual play for Stage-A training scenarios.
# This runs scenario 0, then 1, then 2.
# Close the Isaac Sim window / let MAX_STEPS finish before the next starts.

MAX_STEPS="${MAX_STEPS:-3000}"
NUM_ENVS="${NUM_ENVS:-1}"

for SC in 0 1 2; do
  echo
  echo "============================================================"
  echo "[HiSAF] Running visual training scenario $SC"
  echo "============================================================"
  SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" \
    bash play_lstm_train_scenario_visual.sh
done
PLAY

chmod +x play_lstm_train_scenarios_012_visual.sh

cat > play_lstm_train_scenarios_012_headless.sh <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Headless batch check for Stage-A training scenarios 0,1,2.

MAX_STEPS="${MAX_STEPS:-2000}"
NUM_ENVS="${NUM_ENVS:-4}"

for SC in 0 1 2; do
  echo
  echo "============================================================"
  echo "[HiSAF] Running headless training scenario $SC"
  echo "============================================================"
  HEADLESS=1 SCENARIO="$SC" NUM_ENVS="$NUM_ENVS" MAX_STEPS="$MAX_STEPS" \
    bash play_lstm_train_scenario_visual.sh
done
PLAY

chmod +x play_lstm_train_scenarios_012_headless.sh

echo "[OK] Created:"
ls -lh \
  play_lstm_train_scenario_visual.sh \
  play_lstm_train_scenarios_012_visual.sh \
  play_lstm_train_scenarios_012_headless.sh
