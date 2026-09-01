#!/usr/bin/env bash
# Play / smoke-check the latest trained Go2 flat locomotion policy.
# Usage:  bash scripts/hisaf/play_loco.sh [NUM_ENVS] [SPEED_TAG] [RUN_DIR]
#   NUM_ENVS  : how many robots (default 16)
#   SPEED_TAG : 1 | 2 | 3  -> which command-speed Play task (default 2)
#   RUN_DIR   : specific run folder name (default: latest)
# Env vars:
#   HEADLESS=1 : no GUI; verifies the checkpoint (normalizer included) loads and steps.
#   CKPT=/abs/path/model_N.pt : force a specific checkpoint (default: highest-numbered).
set -euo pipefail
cd "$(cd "$(dirname "$0")"/../.. && pwd)"   # scripts/hisaf/ -> repo root

NUM_ENVS="${1:-16}"
SPEED="${2:-2}"
EXP="hisaf_go2_flat_locomotion_basic"
LOGDIR="logs/rsl_rl/${EXP}"
TASK="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-${SPEED}ms-Play-v0"

if [ -n "${3:-}" ]; then
  RUN="$3"
else
  RUN="$(find "${LOGDIR}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null \
          | sort -nr | head -n1 | cut -d' ' -f2- | xargs -r basename)"
fi
if [ -z "${RUN:-}" ]; then
  echo "[ERROR] no run found under ${LOGDIR}" >&2; exit 1
fi

# Resolve the highest-numbered model_<N>.pt as an absolute path (play needs a real file).
if [ -z "${CKPT:-}" ]; then
  CKPT="$(find "${LOGDIR}/${RUN}" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' 2>/dev/null \
          | sed -E 's/model_([0-9]+)\.pt/\1 &/' | sort -nr | head -n1 | cut -d' ' -f2-)"
  CKPT="${LOGDIR}/${RUN}/${CKPT}"
fi
if [ ! -f "${CKPT}" ]; then
  echo "[ERROR] checkpoint not found: ${CKPT}" >&2; exit 1
fi

EXTRA=()
if [ "${HEADLESS:-0}" = "1" ]; then
  EXTRA+=(--headless)
  MODE="HEADLESS (no GUI, checkpoint/normalizer load check)"
else
  MODE="GUI"
fi

echo "[PLAY] mode=${MODE}"
echo "[PLAY] task=${TASK}  num_envs=${NUM_ENVS}"
echo "[PLAY] ckpt=${CKPT}"
python scripts/rsl_rl/play_with_hisaf_tasks.py \
  --task "${TASK}" \
  --num_envs "${NUM_ENVS}" \
  --checkpoint "${CKPT}" \
  ${EXTRA[@]+"${EXTRA[@]}"}
