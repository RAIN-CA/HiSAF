#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

echo "============================================================"
echo "[1/5] Static compile check"
echo "============================================================"

python -m py_compile \
  source/hisaf/hisaf/locomotion/go2_official_bridge.py \
  source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py \
  source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
  source/hisaf/hisaf/learning/models/temporal_predictive_lstm.py \
  source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py

echo
echo "============================================================"
echo "[2/5] Check LSTM registry aliases"
echo "============================================================"

grep -RIn \
  "predictive_lstm\|temporal_predictive_lstm\|future_lstm\|rollout_lstm\|HiSAFPredictiveLSTMSharedModel" \
  source/hisaf/hisaf/learning \
  scripts/skrl \
  | head -n 120

echo
echo "============================================================"
echo "[3/5] Check action space and 3x3x3 command classes"
echo "============================================================"

grep -n \
  "action_space =\|vx_num_classes\|vy_num_classes\|yaw_num_classes\|max_command_vx\|max_command_vy\|max_command_wz" \
  source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py

echo
echo "============================================================"
echo "[4/5] LSTM play initialization probe, random weights, checkpoint skipped"
echo "============================================================"

mkdir -p tmp/loco_debug_logs
LOG="tmp/loco_debug_logs/lstm_play_init_probe_$(date +%Y%m%d_%H%M%S).log"

HEADLESS=1 \
HISAF_MODEL_TYPE=temporal_predictive_lstm \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS=80 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID=2 \
HISAF_DEBUG_VY_ID=1 \
HISAF_DEBUG_WZ_ID=1 \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=20 \
HISAF_LOCO_DEBUG_MAX=120 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=40 \
HISAF_LOCO_OBS_DEBUG_MAX=120 \
bash play.sh 0 1 2>&1 | tee "$LOG"

echo
echo "============================================================"
echo "[5/5] Key lines"
echo "LOG=$LOG"
echo "============================================================"

grep -n \
  "HISAF_MODEL_TYPE\|Model class\|HiSAFPredictiveLSTMSharedModel\|policy_layer.*out_features=9\|official_no_scale\|selected_vx_ids\|selected_vy_ids\|selected_wz_ids\|locomotion_command_0\|obs_0_command_9_12\|root_lin_vel_b_0\|Traceback\|RuntimeError\|size mismatch" \
  "$LOG" | head -n 300 || true

echo
echo "[OK] LSTM official bridge pre-train test finished"
