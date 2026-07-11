#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ABLATION_CONFIGS="${ABLATION_CONFIGS:-configs/experiments/ablation_configurable_full.yaml,configs/experiments/ablation_no_velocity_token.yaml,configs/experiments/ablation_no_future_rollout.yaml}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

find_existing_checkpoint() {
  local cfg="$1"

  case "$cfg" in
    *ablation_configurable_full.yaml)
      find logs/skrl/hisaf_go2_avoidance_direct -path '*ablation_configurable_full*8000*/checkpoints/best_agent.pt' -print -quit 2>/dev/null
      ;;
    *ablation_no_velocity_token.yaml)
      find logs/skrl/hisaf_go2_avoidance_direct -path '*ablation_no_velocity_token*8000*/checkpoints/best_agent.pt' -print -quit 2>/dev/null
      ;;
    *ablation_no_future_rollout.yaml)
      find logs/skrl/hisaf_go2_avoidance_direct -path '*ablation_no_future_rollout*8000*/checkpoints/best_agent.pt' -print -quit 2>/dev/null
      ;;
  esac
}

IFS=',' read -ra CFG_ARRAY <<< "$ABLATION_CONFIGS"

for cfg in "${CFG_ARRAY[@]}"; do
  cfg="$(echo "$cfg" | xargs)"
  [ -z "$cfg" ] && continue

  if [ ! -f "$cfg" ]; then
    echo "[ERROR] missing config: $cfg"
    exit 1
  fi

  existing="$(find_existing_checkpoint "$cfg" || true)"
  if [ "$SKIP_EXISTING" = "1" ] && [ -n "$existing" ]; then
    echo "[SKIP] existing checkpoint for $cfg"
    echo "  $existing"
    continue
  fi

  echo "============================================================"
  echo "[Exp4][Train] $cfg"
  echo "============================================================"

  EXPERIMENT_CONFIG="$cfg" bash train.sh
done

python scripts/hisaf/prepare_exp4_ablation_registry.py
