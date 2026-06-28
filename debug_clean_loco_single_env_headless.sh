#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

MODE="${MODE:-policy}"   # policy or force
SCENARIO="${SCENARIO:-0}"
NUM_ENVS="${NUM_ENVS:-1}"
MAX_STEPS="${MAX_STEPS:-600}"

VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/loco_debug_logs/clean_single_${MODE}_vx${VX_ID}_vy${VY_ID}_wz${WZ_ID}_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

if [ "${MODE}" = "force" ]; then
  FORCE=1
  DEBUG_POLICY=0
else
  FORCE=0
  DEBUG_POLICY=1
fi

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND="${FORCE}" \
HISAF_DEBUG_POLICY_COMMAND="${DEBUG_POLICY}" \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=900 \
HISAF_LOCO_OBS_DEBUG=1 \
HISAF_LOCO_OBS_DEBUG_EVERY=120 \
HISAF_LOCO_OBS_DEBUG_MAX=900 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${LOG}"

echo
echo "============================================================"
echo "[HiSAF] Clean single-env key lines"
echo "LOG=${LOG}"
echo "============================================================"

grep -n \
  "HISAF_DEBUG_POLICY_COMMAND\\|HISAF_FORCE_FORWARD_COMMAND\\|selected_vx_ids\\|selected_vy_ids\\|selected_wz_ids\\|locomotion_command_0\\|locomotion_desired_command_0\\|command_b_0\\|obs_0_command_slice_9_12\\|locomotion_action_absmax\\|joint_delta_absmax\\|root_lin_vel_b_mean\\|root_lin_vel_b_0\\|root_ang_vel_b_0\\|root_pos_w_0\\|adapter failed\\|Traceback" \
  "${LOG}" | head -n 600 || true
