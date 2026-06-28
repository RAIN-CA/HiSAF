#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

RUN_DIR="logs/skrl/hisaf_go2_avoidance_direct/2026-06-22_01-25-04_ppo_torch_stageA_static_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05_4000iter_2048env"

TASK_CKPT="$RUN_DIR/checkpoints/agent_3250.pt"
SAFETY_CKPT="$RUN_DIR/checkpoints/agent_62750.pt"

print_list() {
  cat <<EOF
============================================================
HiSAF candidate play tests
============================================================

[1] task candidate   agent_3250.pt   scenario=1 static center
[2] task candidate   agent_3250.pt   scenario=2 static offset
[3] safety candidate agent_62750.pt  scenario=1 static center
[4] safety candidate agent_62750.pt  scenario=2 static offset

Usage:
  ./test.sh list
  ./test.sh 1
  ./test.sh 2
  ./test.sh 3
  ./test.sh 4

Current paths:
  RUN_DIR=$RUN_DIR
  TASK_CKPT=$TASK_CKPT
  SAFETY_CKPT=$SAFETY_CKPT
============================================================
EOF
}

run_one() {
  local id="$1"
  local ckpt=""
  local scenario=""
  local label=""

  case "$id" in
    1)
      ckpt="$TASK_CKPT"
      scenario="1"
      label="[1] task candidate agent_3250.pt | scenario=1 static center"
      ;;
    2)
      ckpt="$TASK_CKPT"
      scenario="2"
      label="[2] task candidate agent_3250.pt | scenario=2 static offset"
      ;;
    3)
      ckpt="$SAFETY_CKPT"
      scenario="1"
      label="[3] safety candidate agent_62750.pt | scenario=1 static center"
      ;;
    4)
      ckpt="$SAFETY_CKPT"
      scenario="2"
      label="[4] safety candidate agent_62750.pt | scenario=2 static offset"
      ;;
    *)
      echo "[ERROR] Unknown test id: $id" >&2
      echo
      print_list
      exit 1
      ;;
  esac

  if [ ! -f "$ckpt" ]; then
    echo "[ERROR] checkpoint not found: $ckpt" >&2
    exit 1
  fi

  echo "============================================================"
  echo "$label"
  echo "CHECKPOINT=$ckpt"
  echo "SCENARIO=$scenario"
  echo "============================================================"

  CHECKPOINT="$ckpt" bash play.sh stage1 "$scenario"
}

main() {
  local id="${1:-list}"

  case "$id" in
    list|ls|help|-h|--help)
      print_list
      ;;
    all)
      for i in 1 2 3 4; do
        echo
        run_one "$i"
      done
      ;;
    *)
      run_one "$id"
      ;;
  esac
}

main "$@"
