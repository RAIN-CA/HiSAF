#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-420}"
STAMP="$(date +%Y%m%d_%H%M%S)"

POLICY_LOG="tmp/loco_debug_logs/compare_2ms_policy_to_loco_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"
FORCE_LOG="tmp/loco_debug_logs/compare_2ms_force_forward_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo "============================================================"
echo "[1/2] policy-to-loco path: action logits -> [2,0,0]"
echo "============================================================"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID=2 \
HISAF_DEBUG_VY_ID=1 \
HISAF_DEBUG_WZ_ID=1 \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=60 \
HISAF_LOCO_OBS_DEBUG_MAX=360 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${POLICY_LOG}"

echo "============================================================"
echo "[2/2] force-forward path: directly publish [2,0,0]"
echo "============================================================"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_FORCE_VX=2.0 \
HISAF_FORCE_VY=0.0 \
HISAF_FORCE_WZ=0.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=60 \
HISAF_LOCO_OBS_DEBUG_MAX=360 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${FORCE_LOG}"

echo
echo "============================================================"
echo "[HiSAF] Compare summary"
echo "POLICY_LOG=${POLICY_LOG}"
echo "FORCE_LOG=${FORCE_LOG}"
echo "============================================================"

grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\\|HISAF_FORCE_FORWARD_COMMAND\\|selected_vx_ids\\|selected_vy_ids\\|selected_wz_ids\\|locomotion_command_0\\|locomotion_desired_command_0\\|command_b_0\\|obs_0_command_slice_9_12\\|obs_0_last_action_slice_36_48\\|locomotion_action_absmax\\|joint_delta_absmax\\|root_lin_vel_b_mean" \
  "${POLICY_LOG}" "${FORCE_LOG}" | head -n 500 || true
