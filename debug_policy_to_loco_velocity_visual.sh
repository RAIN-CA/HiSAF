#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"

# Component action ids:
# vx_id: 0=-2m/s, 1=0, 2=+2m/s
# vy_id: 0=-1m/s, 1=0, 2=+1m/s
# wz_id: 0=-2rad/s, 1=0, 2=+2rad/s
VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

HEADLESS=0 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}"
