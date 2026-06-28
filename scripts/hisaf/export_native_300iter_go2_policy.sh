#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"
HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"

TASK_NAME="Isaac-Velocity-Flat-Unitree-Go2-v0"

SRC_DIR="${HISAF_ROOT}/third_party/go2_locomotion/isaaclab_native_go2_flat_300iter_20260520_162241"
SRC_CKPT="${SRC_DIR}/checkpoints/model_latest.pt"

IMPORT_RUN_NAME="hisaf_native_go2_flat_300iter_import"
ISAACLAB_RUN_ROOT="${ISAACLAB_ROOT}/logs/rsl_rl/unitree_go2_flat"
ISAACLAB_IMPORT_RUN="${ISAACLAB_RUN_ROOT}/${IMPORT_RUN_NAME}"

OUT_EXPORTED="${SRC_DIR}/exported"
OUT_META="${SRC_DIR}/metadata"
OUT_LOGS="${SRC_DIR}/logs"

mkdir -p "${ISAACLAB_IMPORT_RUN}" "${OUT_EXPORTED}" "${OUT_META}" "${OUT_LOGS}"

if [ ! -f "${SRC_CKPT}" ]; then
  echo "[ERROR] checkpoint not found: ${SRC_CKPT}"
  exit 1
fi

rm -rf "${ISAACLAB_IMPORT_RUN}/exported"
rm -f "${ISAACLAB_IMPORT_RUN}/model_latest.pt" "${ISAACLAB_IMPORT_RUN}/model_300.pt"

cp -av "${SRC_CKPT}" "${ISAACLAB_IMPORT_RUN}/model_latest.pt"
cp -av "${SRC_CKPT}" "${ISAACLAB_IMPORT_RUN}/model_300.pt"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUT_LOGS}/export_model_latest_${STAMP}.log"

cd "${ISAACLAB_ROOT}"

echo "============================================================"
echo "[HiSAF] Export native Go2 locomotion checkpoint"
echo "TASK_NAME=${TASK_NAME}"
echo "SRC_CKPT=${SRC_CKPT}"
echo "ISAACLAB_IMPORT_RUN=${ISAACLAB_IMPORT_RUN}"
echo "OUT_EXPORTED=${OUT_EXPORTED}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

set +e
timeout 180s "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task "${TASK_NAME}" \
  --num_envs 16 \
  --checkpoint "${ISAACLAB_IMPORT_RUN}/model_latest.pt" \
  --headless \
  2>&1 | tee "${LOG_FILE}"
STATUS=${PIPESTATUS[0]}
set -e

echo "[HiSAF] play/export status: ${STATUS}" | tee -a "${LOG_FILE}"

# 124 means timeout. That is acceptable because play.py keeps running after export.
if [ "${STATUS}" -ne 0 ] && [ "${STATUS}" -ne 124 ]; then
  echo "[ERROR] play.py failed before export. Last 160 log lines:" | tee -a "${LOG_FILE}"
  tail -n 160 "${LOG_FILE}" | tee -a "${LOG_FILE}"
  exit "${STATUS}"
fi

echo "[HiSAF] Files under import run:" | tee -a "${LOG_FILE}"
find "${ISAACLAB_IMPORT_RUN}" -maxdepth 8 -type f | sort | tee -a "${LOG_FILE}"

POLICY_PT="$(find "${ISAACLAB_IMPORT_RUN}" -type f -name "policy.pt" -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
POLICY_ONNX="$(find "${ISAACLAB_IMPORT_RUN}" -type f -name "policy.onnx" -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"

if [ -z "${POLICY_PT}" ]; then
  echo "[ERROR] exported policy.pt not found under ${ISAACLAB_IMPORT_RUN}" | tee -a "${LOG_FILE}"
  exit 1
fi

cp -av "${POLICY_PT}" "${OUT_EXPORTED}/policy.pt" | tee -a "${LOG_FILE}"

if [ -n "${POLICY_ONNX}" ]; then
  cp -av "${POLICY_ONNX}" "${OUT_EXPORTED}/policy.onnx" | tee -a "${LOG_FILE}"
fi

{
  echo "EXPORT_TIME=$(date --iso-8601=seconds)"
  echo "TASK_NAME=${TASK_NAME}"
  echo "SRC_CKPT=${SRC_CKPT}"
  echo "ISAACLAB_IMPORT_RUN=${ISAACLAB_IMPORT_RUN}"
  echo "SOURCE_POLICY_PT=${POLICY_PT}"
  echo "SOURCE_POLICY_ONNX=${POLICY_ONNX}"
  echo "LOCAL_POLICY_PT=${OUT_EXPORTED}/policy.pt"
  echo "LOCAL_POLICY_ONNX=${OUT_EXPORTED}/policy.onnx"
  echo "COMMAND_INTERFACE=[vx_body, vy_body, wz_body]"
} | tee "${OUT_META}/exported_policy.meta"

echo "============================================================"
echo "[HiSAF] Export finished"
echo "LOCAL_POLICY_PT=${OUT_EXPORTED}/policy.pt"
echo "============================================================"
