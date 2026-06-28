#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

cp -av train.sh "tmp/train.sh.bak_$(date +%Y%m%d_%H%M%S)"

python - <<'PY'
from pathlib import Path

p = Path("train.sh")
text = p.read_text()

old = '''MODEL_TYPE="${MODEL_TYPE:-temporal_heatmap_crossattn}"
NUM_ENVS="${NUM_ENVS:-1024}"
STAGE_A_ITERS="${STAGE_A_ITERS:-4000}"
STAGE_B_ITERS="${STAGE_B_ITERS:-4000}"

STAGE_A_SCENARIOS="${STAGE_A_SCENARIOS:-0,1,2}"
STAGE_B_SCENARIOS="${STAGE_B_SCENARIOS:-0,1,2,3}"

STAGE_A_SUFFIX="${STAGE_A_SUFFIX:-stageA_static_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05}"
STAGE_B_SUFFIX="${STAGE_B_SUFFIX:-stageB_dynamic_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05_from_stageA}"
'''

new = '''MODEL_TYPE="${MODEL_TYPE:-temporal_heatmap_crossattn}"
NUM_ENVS="${NUM_ENVS:-1024}"

# Compatibility aliases:
#   MAX_ITERATIONS applies to Stage A for single-stage smoke/full training.
#   HISAF_EXPERIMENT_SUFFIX applies to Stage A suffix.
#
# Prefer explicit STAGE_A_ITERS / STAGE_A_SUFFIX for curriculum runs.
STAGE_A_ITERS="${STAGE_A_ITERS:-${MAX_ITERATIONS:-4000}}"
STAGE_B_ITERS="${STAGE_B_ITERS:-4000}"

STAGE_A_SCENARIOS="${STAGE_A_SCENARIOS:-0,1,2}"
STAGE_B_SCENARIOS="${STAGE_B_SCENARIOS:-0,1,2,3}"

STAGE_A_SUFFIX="${STAGE_A_SUFFIX:-${HISAF_EXPERIMENT_SUFFIX:-stageA_static_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05}}"
STAGE_B_SUFFIX="${STAGE_B_SUFFIX:-stageB_dynamic_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05_from_stageA}"
'''

if old not in text:
    raise RuntimeError("Could not find train.sh variable block")
text = text.replace(old, new)

p.write_text(text)
print("[OK] train.sh now supports MAX_ITERATIONS and HISAF_EXPERIMENT_SUFFIX aliases")
PY

bash -n train.sh

grep -n "MAX_ITERATIONS\\|HISAF_EXPERIMENT_SUFFIX\\|STAGE_A_ITERS\\|STAGE_A_SUFFIX" train.sh | head -n 80
