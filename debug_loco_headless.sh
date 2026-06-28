#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-300}"
STAMP="$(date +%Y%m%d_%H%M%S)"

echo "============================================================"
echo "[HiSAF] Headless loco debug"
echo "SCENARIO=${SCENARIO}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_STEPS=${MAX_STEPS}"
echo "============================================================"

FORCE_LOG="tmp/loco_debug_logs/force_forward_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"
POLICY_LOG="tmp/loco_debug_logs/policy_debug_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

echo
echo "============================================================"
echo "[1/2] Force-forward low-level locomotion test"
echo "LOG=${FORCE_LOG}"
echo "============================================================"

HEADLESS=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=20 \
HISAF_LOCO_DEBUG_MAX=240 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${FORCE_LOG}"

echo
echo "============================================================"
echo "[2/2] Normal policy-to-locomotion debug"
echo "LOG=${POLICY_LOG}"
echo "============================================================"

HEADLESS=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=20 \
HISAF_LOCO_DEBUG_MAX=240 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${POLICY_LOG}"

echo
echo "============================================================"
echo "[HiSAF] Debug finished"
echo "FORCE_LOG=${FORCE_LOG}"
echo "POLICY_LOG=${POLICY_LOG}"
echo
echo "Quick grep:"
grep -RIn \
  "Loaded Go2 RSL-RL\|failed to load RSL-RL\|JointPDStand\|LOCO_DEBUG\|locomotion_policy:\|locomotion_command_mean\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed" \
  "${FORCE_LOG}" "${POLICY_LOG}" || true
echo "============================================================"
