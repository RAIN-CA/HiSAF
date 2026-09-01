#!/usr/bin/env bash
# 一次性训练4个消融模型(configurable + 各开关),配置与正式full完全一致:
#   DangerActiveStable task(32x32 gaussian BEV + danger + 线性惩罚 + 关后退 + 碰撞修复)
#   + 归一化(skrl_ppo_cfg.yaml全局) + seed42 + 10000iter + 场景1-8,15
# full用现有稳定版(vel_token, 不重训)。这里补齐4个消融变体。
# 断点续跑:已训完的自动跳过。
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

SEED="${SEED:-42}"
ITERS="${ITERS:-10000}"
NUM_ENVS="${NUM_ENVS:-2048}"
GRID="${GRID:-32}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0"
SCEN="1,2,3,4,5,6,7,8,15"
LOGROOT="logs/skrl/hisaf_go2_avoidance_direct"

# 消融定义: label -> 环境变量开关(其余开关默认True)
# 注意 bash 3.x 无关联数组保序,用并列数组
LABELS=(
  "no_velocity_token"
  "no_future_rollout"
  "no_goal_cross_attn_decoder"
  "no_velocity_token_no_future_rollout"
)
# 每个消融的开关设置(configurable模型读这些env var)
declare -A SW
SW["no_velocity_token"]="HISAF_MODEL_USE_VELOCITY_TOKEN=0 HISAF_MODEL_VELOCITY_FUSION=none HISAF_MODEL_FUTURE_STEPS=5 HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1"
SW["no_future_rollout"]="HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add HISAF_MODEL_FUTURE_STEPS=0 HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1"
SW["no_goal_cross_attn_decoder"]="HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add HISAF_MODEL_FUTURE_STEPS=5 HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0"
SW["no_velocity_token_no_future_rollout"]="HISAF_MODEL_USE_VELOCITY_TOKEN=0 HISAF_MODEL_VELOCITY_FUSION=none HISAF_MODEL_FUTURE_STEPS=0 HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1"

echo "###############################################################"
echo "# 训练4个消融 seed=$SEED iters=$ITERS grid=$GRID"
echo "# task=$TASK"
echo "# 场景=$SCEN"
echo "###############################################################"

for label in "${LABELS[@]}"; do
  suffix="ablation_${label}_v2_seed${SEED}"
  # 断点续跑: 已有完成的run则跳过
  existing=$(ls -1dt "$LOGROOT"/*"${suffix}"*/ 2>/dev/null | head -1)
  if [ -n "$existing" ] && [ -f "$existing/checkpoints/agent_$((ITERS*32)).pt" ]; then
    echo ""
    echo "===== [$label] 已训完(找到 $existing),跳过 ====="
    continue
  fi

  echo ""
  echo "==============================================================="
  echo "===== 训练消融: $label ====="
  echo "开关: ${SW[$label]}"
  echo "==============================================================="

  env ${SW[$label]} \
    HISAF_MODEL_GRID_SIZE="$GRID" \
    SEED="$SEED" \
    MODEL_TYPE=configurable \
    TASK="$TASK" \
    STAGE_A_SCENARIOS="$SCEN" \
    STAGE_A_SUFFIX="$suffix" \
    HISAF_EXPERIMENT_SUFFIX="$suffix" \
    STAGE_A_ITERS="$ITERS" \
    NUM_ENVS="$NUM_ENVS" \
    bash train.sh stage_a 2>&1 | tee "/tmp/train_${suffix}.log"

  echo "[完成] $label"
done

echo ""
echo "###############################################################"
echo "# 全部4个消融训练完成 (seed=$SEED)"
echo "###############################################################"
ls -1dt "$LOGROOT"/*ablation*v2_seed${SEED}*/ 2>/dev/null | while read d; do
  echo "  $(basename $d)"
done
