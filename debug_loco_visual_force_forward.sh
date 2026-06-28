#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"

echo "============================================================"
echo "[HiSAF] Visual force-forward loco debug"
echo "Purpose: bypass HiSAF policy and send vx=3.0 to 3ms locomotion"
echo "SCENARIO=${SCENARIO}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "============================================================"

HEADLESS=0 \
HISAF_FORCE_FORWARD_COMMAND=1 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=300 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}"
