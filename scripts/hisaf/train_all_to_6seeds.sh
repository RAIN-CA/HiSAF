#!/usr/bin/env bash
# 把所有实验模型补齐到 6 个训练种子(目标种子: 42 43 44 45 46 47)。
# 每个模型按"缺哪个补哪个"训练(已存在的自动跳过):
#   full/noroll/final8000 已有 42/43/44 -> 只补 45/46/47
#   no_vel/no_goal/joint  只有 42       -> 补 43/44/45/46/47
# 断点续跑:中断后重跑同一条命令会自动续。
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."   # -> repo root

TARGET_SEEDS="${TARGET_SEEDS:-42 43 44 45 46 47}"
LOG_ROOT="logs/skrl/hisaf_go2_avoidance_direct"

# 判断某 (suffix_core, seed) 是否已训完
have_seed () {  # $1=suffix_core  $2=seed
  local core="$1" s="$2" pat
  if [ "$s" = 42 ]; then
    # seed42 = 不带 _seed 的原始 run
    for d in ${LOG_ROOT}/*"${core}"/; do
      [ -d "${d}checkpoints" ] && case "$d" in *_seed*) : ;; *) return 0 ;; esac
    done
    return 1
  else
    ls -d ${LOG_ROOT}/*"${core}"_seed${s}*/checkpoints >/dev/null 2>&1 && return 0 || return 1
  fi
}
missing_seeds () {  # $1=suffix_core  -> 打印缺失的 seed
  local core="$1" s out=""
  for s in $TARGET_SEEDS; do have_seed "$core" "$s" || out="$out $s"; done
  echo "$out" | sed 's/^ *//'
}

echo "############ 补齐所有模型到 6 seeds (目标: $TARGET_SEEDS) ############"

# ---------- 1) final8000 (原生 vel_token,直接法) ----------
F8_CORE="velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env"
miss="$(missing_seeds "$F8_CORE")"
echo ""; echo "===== final8000  缺失种子: [${miss:-无}] ====="
if [ -n "$miss" ]; then SEEDS="$miss" bash scripts/hisaf/train_final8000_seeds.sh; else echo "[skip] final8000 已齐 6 seeds"; fi

# ---------- 2) 5 个消融模型 (config 驱动) ----------
# 每个 cfg 单独算缺失种子,再交给 train_seed_replicates.sh
declare -A CFG_CORE=(
  ["configs/experiments/ablation_configurable_full.yaml"]="ablation_configurable_full_8000"
  ["configs/experiments/ablation_no_future_rollout.yaml"]="ablation_no_future_rollout_8000"
  ["configs/experiments/ablation_no_velocity_token.yaml"]="ablation_no_velocity_token_8000"
  ["configs/experiments/ablation_no_goal_cross_attn_decoder.yaml"]="ablation_no_goal_cross_attn_decoder_8000"
  ["configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml"]="ablation_no_velocity_token_no_future_rollout_8000"
)
for cfg in \
  configs/experiments/ablation_configurable_full.yaml \
  configs/experiments/ablation_no_future_rollout.yaml \
  configs/experiments/ablation_no_velocity_token.yaml \
  configs/experiments/ablation_no_goal_cross_attn_decoder.yaml \
  configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml ; do
  core="${CFG_CORE[$cfg]}"
  miss="$(missing_seeds "$core")"
  echo ""; echo "===== $core  缺失种子: [${miss:-无}] ====="
  if [ -n "$miss" ]; then
    SEEDS="$miss" VARIANT_CFGS="$cfg" bash scripts/hisaf/train_seed_replicates.sh
  else
    echo "[skip] $core 已齐 6 seeds"
  fi
done

echo ""; echo "[OK] 全部模型补齐至 6 seeds 完成"
