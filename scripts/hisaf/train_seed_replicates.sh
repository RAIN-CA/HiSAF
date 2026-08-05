#!/usr/bin/env bash
# 训练 full / noroll 的种子复现(单阶段 8000 iter),每个种子带 _seed<N> 后缀。
# 现有 checkpoint = seed 42(agent 默认)。默认补 43 44 -> 凑成 n=3。
#   SEEDS="43"        只补一个 -> n=2(更省)
#   VARIANT_CFGS=...  自定义要跑的消融
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SEEDS="${SEEDS:-43 44}"
VARIANT_CFGS="${VARIANT_CFGS:-configs/experiments/ablation_configurable_full.yaml configs/experiments/ablation_no_future_rollout.yaml}"

for seed in $SEEDS; do
  for cfg in $VARIANT_CFGS; do
    [ -f "$cfg" ] || { echo "[ERR] 缺 config: $cfg"; exit 1; }
    base="$(grep -E '^[[:space:]]*suffix:' "$cfg" | head -1 | sed 's/.*suffix:[[:space:]]*//; s/[[:space:]]*$//')"
    suffix="${base}_seed${seed}"
    echo "==================================================================="
    echo "[seed-train] cfg=$cfg  seed=$seed  suffix=$suffix"
    echo "==================================================================="
    if ls -d logs/skrl/hisaf_go2_avoidance_direct/*"${suffix}"*/checkpoints >/dev/null 2>&1; then
      echo "[skip] 已存在 $suffix"; continue
    fi
    SEED="$seed" STAGE_A_SUFFIX="$suffix" HISAF_EXPERIMENT_SUFFIX="$suffix" \
    EXPERIMENT_CONFIG="$cfg" \
    bash train.sh stage_a
  done
done
echo "[OK] 种子复现训练完成"
