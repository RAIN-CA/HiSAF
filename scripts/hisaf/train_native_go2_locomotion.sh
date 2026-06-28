#!/usr/bin/env bash
set -euo pipefail

# ==============================
# HiSAF Native IsaacLab GO2 Locomotion Training
# ==============================

ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"
HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"

TASK_NAME="Isaac-Velocity-Flat-Unitree-Go2-v0"
NUM_ENVS="64"

RUN_NAME="hisaf_native_go2_flat_1024"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${RUN_NAME}_${STAMP}"

LOCO_ROOT="${HISAF_ROOT}/third_party/go2_locomotion/isaaclab_native_go2_flat"
LOCO_CHECKPOINT_DIR="${LOCO_ROOT}/checkpoints"
LOCO_LOG_DIR="${LOCO_ROOT}/logs"
LOCO_META_DIR="${LOCO_ROOT}/metadata"

TRAIN_SCRIPT="${ISAACLAB_ROOT}/scripts/reinforcement_learning/rsl_rl/train.py"
ISAACLAB_SH="${ISAACLAB_ROOT}/isaaclab.sh"

mkdir -p "${LOCO_CHECKPOINT_DIR}" "${LOCO_LOG_DIR}" "${LOCO_META_DIR}"

echo "============================================================"
echo "[HiSAF] Native GO2 locomotion training"
echo "============================================================"
echo "ISAACLAB_ROOT=${ISAACLAB_ROOT}"
echo "HISAF_ROOT=${HISAF_ROOT}"
echo "TASK_NAME=${TASK_NAME}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "RUN_NAME=${RUN_NAME}"
echo "RUN_TAG=${RUN_TAG}"
echo "LOCO_ROOT=${LOCO_ROOT}"
echo "TRAIN_SCRIPT=${TRAIN_SCRIPT}"
echo "============================================================"

if [ ! -f "${ISAACLAB_SH}" ]; then
  echo "[ERROR] IsaacLab launcher not found: ${ISAACLAB_SH}"
  exit 1
fi

if [ ! -f "${TRAIN_SCRIPT}" ]; then
  echo "[ERROR] RSL-RL train script not found: ${TRAIN_SCRIPT}"
  echo "[INFO] Searching possible train.py paths:"
  find "${ISAACLAB_ROOT}/scripts" -type f -path "*rsl_rl*train.py" -o -type f -name "train.py" | sort || true
  exit 1
fi

{
  echo "RUN_TAG=${RUN_TAG}"
  echo "RUN_NAME=${RUN_NAME}"
  echo "TASK_NAME=${TASK_NAME}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "START_TIME=$(date --iso-8601=seconds)"
  echo "ISAACLAB_ROOT=${ISAACLAB_ROOT}"
  echo "HISAF_ROOT=${HISAF_ROOT}"
  echo "LOCO_ROOT=${LOCO_ROOT}"
  echo "TRAIN_SCRIPT=${TRAIN_SCRIPT}"
  echo "HARDWARE_NOTE=40GB_RAM_24GB_VRAM"
} | tee "${LOCO_META_DIR}/${RUN_TAG}.meta"

cd "${ISAACLAB_ROOT}"

echo "[HiSAF] Starting training..."
echo "[HiSAF] Log file: ${LOCO_LOG_DIR}/${RUN_TAG}.log"

"${ISAACLAB_SH}" -p "${TRAIN_SCRIPT}" \
  --task "${TASK_NAME}" \
  --num_envs "${NUM_ENVS}" \
  --headless \
  --run_name "${RUN_TAG}" \
  2>&1 | tee "${LOCO_LOG_DIR}/${RUN_TAG}.log"

echo "[HiSAF] Training command finished."

# Try to sync latest checkpoint into HiSAF locomotion directory.
echo "[HiSAF] Searching latest RSL-RL checkpoint..."

LATEST_CKPT="$(find "${ISAACLAB_ROOT}/logs/rsl_rl" -type f -name 'model_*.pt' 2>/dev/null \
  | grep -Ei 'go2|unitree|velocity|flat|hisaf_native_go2_flat' \
  | sort \
  | tail -n 1 || true)"

if [ -z "${LATEST_CKPT}" ]; then
  echo "[WARN] Could not find matching checkpoint automatically."
  echo "[WARN] Check manually under: ${ISAACLAB_ROOT}/logs/rsl_rl"
else
  LATEST_RUN_DIR="$(dirname "${LATEST_CKPT}")"
  LOCAL_RUN_COPY="${LOCO_CHECKPOINT_DIR}/$(basename "${LATEST_RUN_DIR}")"

  echo "[HiSAF] Latest checkpoint: ${LATEST_CKPT}"
  echo "[HiSAF] Latest run dir: ${LATEST_RUN_DIR}"
  echo "[HiSAF] Copying run dir to: ${LOCAL_RUN_COPY}"

  rm -rf "${LOCAL_RUN_COPY}"
  cp -a "${LATEST_RUN_DIR}" "${LOCAL_RUN_COPY}"

  cp -av "${LATEST_CKPT}" "${LOCO_ROOT}/latest_model.pt"
  ln -sfn "${LOCAL_RUN_COPY}" "${LOCO_ROOT}/latest_run"

  {
    echo "SYNC_TIME=$(date --iso-8601=seconds)"
    echo "LATEST_CKPT=${LATEST_CKPT}"
    echo "LATEST_RUN_DIR=${LATEST_RUN_DIR}"
    echo "LOCAL_RUN_COPY=${LOCAL_RUN_COPY}"
    echo "LOCAL_LATEST_MODEL=${LOCO_ROOT}/latest_model.pt"
    echo "LOCAL_LATEST_RUN=${LOCO_ROOT}/latest_run"
  } | tee "${LOCO_META_DIR}/latest_checkpoint.meta"
fi

echo "============================================================"
echo "[HiSAF] Done"
echo "============================================================"
echo "Locomotion root:"
echo "  ${LOCO_ROOT}"
echo "Logs:"
echo "  ${LOCO_LOG_DIR}"
echo "Metadata:"
echo "  ${LOCO_META_DIR}"
echo "Latest model, if found:"
echo "  ${LOCO_ROOT}/latest_model.pt"
echo "============================================================"
