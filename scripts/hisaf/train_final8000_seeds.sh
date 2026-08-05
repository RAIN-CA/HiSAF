#!/usr/bin/env bash
# 补齐 final8000 的多训练种子(原生 vel_token,直接法,不走 EXPERIMENT_CONFIG)。
# 传入多个 seed -> 检索已训完的跳过、只补缺的。
#   seed 42 = 原始未打 tag 的 run(2026-07-03),已存在则跳过、绝不重训(它是论文 canonical)。
#   seed 43/44 = 带 _seed 标签的新 run。
# 用法: SEEDS="42 43 44" bash scripts/hisaf/train_final8000_seeds.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SEEDS="${SEEDS:-42 43 44}"
BASE="velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env"
LOG_ROOT="logs/skrl/hisaf_go2_avoidance_direct"

for s in $SEEDS; do
  if [ "$s" = 42 ]; then
    suffix="$BASE"
    if ls -d ${LOG_ROOT}/*${BASE}/checkpoints >/dev/null 2>&1; then
      echo "[skip] seed 42 = 原始 final8000 已存在,不重训"; continue
    fi
  else
    suffix="${BASE}_seed${s}"
    if ls -d ${LOG_ROOT}/*${suffix}*/checkpoints >/dev/null 2>&1; then
      echo "[skip] seed $s 已存在: $suffix"; continue
    fi
  fi
  echo "==================== 训练 final8000 seed $s  (suffix=$suffix) ===================="
  SEED="$s" \
  MODEL_TYPE=temporal_predictive_lstm_vel_token \
  STAGE_A_SUFFIX="$suffix" HISAF_EXPERIMENT_SUFFIX="$suffix" \
  STAGE_A_ITERS=8000 NUM_ENVS=2048 \
  bash train.sh stage_a
done
echo "[OK] final8000 种子补齐完成"
