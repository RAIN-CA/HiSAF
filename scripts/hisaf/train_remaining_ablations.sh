#!/usr/bin/env bash
# 独立训练"剩余三个消融模型"的种子,用于在新服务器上跑:
#   no_velocity_token / no_goal_cross_attn_decoder / no_velocity_token_no_future_rollout(joint)
# 默认补 43 44 45 46 47(seed42 保留在主机 dion-3090,是 Exp4 canonical,不在此重训)。
#   若新机要自成一套完整 6 seeds(含 42): SEEDS="42 43 44 45 46 47" bash 本脚本
# 断点续跑:查本机 logs/,已训完的自动跳过。单阶段 8000-iter,复用 train_seed_replicates.sh。
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."   # -> repo root

SEEDS="${SEEDS:-43 44 45 46 47}"
export SEEDS

echo "###############################################################"
echo "# 剩余消融独立训练  SEEDS=[$SEEDS]"
echo "#   no_velocity_token / no_goal_cross_attn_decoder / joint"
echo "###############################################################"

VARIANT_CFGS="configs/experiments/ablation_no_velocity_token.yaml configs/experiments/ablation_no_goal_cross_attn_decoder.yaml configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml" \
bash scripts/hisaf/train_seed_replicates.sh

echo ""; echo "[OK] 剩余三个消融模型的种子训练完成 (SEEDS=[$SEEDS])"
echo "提醒:训完把这些 run(或 best_agent.pt)拷回主机汇总,再统一进 manifest 跑 6 种子评估。"
