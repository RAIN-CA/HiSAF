#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-300}"
STAMP="$(date +%Y%m%d_%H%M%S)"

FORCE_LOG="tmp/loco_debug_logs/after_fix_force_forward_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"
POLICY_LOG="tmp/loco_debug_logs/after_fix_policy_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo "============================================================"
echo "[1/2] force-forward after fix"
echo "============================================================"

HEADLESS=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=300 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${FORCE_LOG}"

echo "============================================================"
echo "[2/2] trained policy after fix"
echo "============================================================"

HEADLESS=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=300 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${POLICY_LOG}"

echo
echo "============================================================"
echo "[HiSAF] Key debug lines"
echo "FORCE_LOG=${FORCE_LOG}"
echo "POLICY_LOG=${POLICY_LOG}"
echo "============================================================"

grep -n \
  "Loaded Go2 RSL-RL locomotion checkpoint\|locomotion adapter loaded\|locomotion_policy:\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback" \
  "${FORCE_LOG}" "${POLICY_LOG}" | head -n 300 || true
