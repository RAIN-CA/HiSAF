#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-500}"
STAMP="$(date +%Y%m%d_%H%M%S)"

FORCE_LOG="tmp/loco_debug_logs/cmd_hold_force_forward_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"
POLICY_LOG="tmp/loco_debug_logs/cmd_hold_policy_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo "============================================================"
echo "[1/2] Force-forward, fixed 3ms command range"
echo "============================================================"

HEADLESS=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=40 \
HISAF_LOCO_DEBUG_MAX=500 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${FORCE_LOG}"

echo "============================================================"
echo "[2/2] Policy command with hold/rate-limit"
echo "============================================================"

HEADLESS=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=40 \
HISAF_LOCO_DEBUG_MAX=500 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${POLICY_LOG}"

echo
echo "============================================================"
echo "[HiSAF] Key lines"
echo "FORCE_LOG=${FORCE_LOG}"
echo "POLICY_LOG=${POLICY_LOG}"
echo "============================================================"

grep -n \
  "locomotion_policy:\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_command_0\|locomotion_desired_command_0\|locomotion_update_rate\|locomotion_publish_timer_0\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback" \
  "${FORCE_LOG}" "${POLICY_LOG}" | head -n 400 || true
