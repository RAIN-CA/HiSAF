#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-360}"

# Component action ids:
# vx_id: 0=-2m/s, 1=0, 2=+2m/s
# vy_id: 0=-1m/s, 1=0, 2=+1m/s
# wz_id: 0=-2rad/s, 1=0, 2=+2rad/s
VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/loco_debug_logs/policy_to_loco_vx${VX_ID}_vy${VY_ID}_wz${WZ_ID}_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${LOG}"

echo
echo "============================================================"
echo "[HiSAF] Key policy-to-loco debug lines"
echo "LOG=${LOG}"
echo "============================================================"

grep -n \
  "HISAF_SKIP_CHECKPOINT_LOAD\|HISAF_DEBUG_POLICY_COMMAND\|selected_vx_ids\|selected_vy_ids\|selected_wz_ids\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_command_0\|locomotion_desired_command_0\|locomotion_update_rate\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback" \
  "${LOG}" | head -n 360 || true
