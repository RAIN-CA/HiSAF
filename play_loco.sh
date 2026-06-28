#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

CHOICE="${1:-3}"
NUM_ENVS="${2:-4}"

case "${CHOICE}" in
  1)
    SPEED_PROFILE="1ms"
    RUN_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623"
    CHECKPOINT="${RUN_DIR}/checkpoints/best.pt"
    DESC="1ms saved prior"
    ;;

  2)
    SPEED_PROFILE="2ms"
    RUN_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_2ms_best_model29600_20260623"
    CHECKPOINT="${RUN_DIR}/checkpoints/best.pt"
    DESC="2ms saved prior"
    ;;

  3)
    SPEED_PROFILE="3ms"
    RUN_DIR="$(find logs/rsl_rl/hisaf_go2_flat_locomotion_basic -maxdepth 1 -type d \
      -name '*bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter*' \
      | sort | tail -n 1)"
    CHECKPOINT="${RUN_DIR}/model_48750.pt"
    DESC="3ms candidate model_48750"
    ;;

  31)
    SPEED_PROFILE="3ms"
    RUN_DIR="$(find logs/rsl_rl/hisaf_go2_flat_locomotion_basic -maxdepth 1 -type d \
      -name '*bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter*' \
      | sort | tail -n 1)"
    CHECKPOINT="${RUN_DIR}/model_48700.pt"
    DESC="3ms candidate model_48700"
    ;;

  32)
    SPEED_PROFILE="3ms"
    RUN_DIR="$(find logs/rsl_rl/hisaf_go2_flat_locomotion_basic -maxdepth 1 -type d \
      -name '*bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter*' \
      | sort | tail -n 1)"
    CHECKPOINT="${RUN_DIR}/model_48650.pt"
    DESC="3ms candidate model_48650"
    ;;

  33)
    SPEED_PROFILE="3ms"
    RUN_DIR="$(find logs/rsl_rl/hisaf_go2_flat_locomotion_basic -maxdepth 1 -type d \
      -name '*bidirectional_3ms_from_current_2ms_policy_only_4096env_20000iter*' \
      | sort | tail -n 1)"
    CHECKPOINT="${RUN_DIR}/model_48600.pt"
    DESC="3ms candidate model_48600"
    ;;

  help|-h|--help)
    echo "Usage:"
    echo "  bash play_loco.sh <choice> [num_envs]"
    echo
    echo "Choices:"
    echo "  1   play 1ms saved prior"
    echo "  2   play 2ms saved prior"
    echo "  3   play 3ms model_48750"
    echo "  31  play 3ms model_48700"
    echo "  32  play 3ms model_48650"
    echo "  33  play 3ms model_48600"
    echo
    echo "Examples:"
    echo "  bash play_loco.sh 3"
    echo "  bash play_loco.sh 2 8"
    exit 0
    ;;

  *)
    echo "[ERROR] unknown choice: ${CHOICE}"
    echo "Run: bash play_loco.sh help"
    exit 2
    ;;
esac

if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
  echo "[ERROR] RUN_DIR not found:"
  echo "  ${RUN_DIR}"
  exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
  echo "[ERROR] checkpoint not found:"
  echo "  ${CHECKPOINT}"
  echo
  echo "Available nearby checkpoints:"
  find "${RUN_DIR}" -type f -name "model_*.pt" \
    | sed -E 's|.*/model_([0-9]+)\.pt|\1 &|' \
    | sort -n \
    | tail -n 30 || true
  exit 1
fi

echo "============================================================"
echo "[HiSAF] Quick locomotion play"
echo "CHOICE=${CHOICE}"
echo "DESC=${DESC}"
echo "SPEED_PROFILE=${SPEED_PROFILE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "RUN_DIR=${RUN_DIR}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "============================================================"

SPEED_PROFILE="${SPEED_PROFILE}" \
NUM_ENVS="${NUM_ENVS}" \
RUN_DIR="${RUN_DIR}" \
CHECKPOINT="${CHECKPOINT}" \
bash play_locomotion_best.sh
