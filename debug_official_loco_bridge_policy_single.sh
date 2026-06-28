#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

MODE=policy \
VX_ID="${VX_ID:-2}" \
VY_ID="${VY_ID:-1}" \
WZ_ID="${WZ_ID:-1}" \
SCENARIO="${SCENARIO:-0}" \
NUM_ENVS="${NUM_ENVS:-1}" \
MAX_STEPS="${MAX_STEPS:-600}" \
HISAF_DIRECT_LOCO_CLAMP_ACTION=0 \
bash debug_clean_loco_single_env_headless.sh
