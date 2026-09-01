#!/usr/bin/env bash
# V4终评链: [A]新消融x3场景 -> [B]慢速scn17 -> [C]旗舰种子 -> [D]双终表
# 中断安全: 任一段被杀, 重跑本脚本会跳过已完成的json继续
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
M4="outputs/v3_eval/matrix_20260821_200750"
SLOW="outputs/v3_eval/scn17_slowdiag"

echo "########## [A] 新消融 x 3场景 x 3seed ##########"
MODELS="v4nosup v4noroll v4noattn" SCENARIOS="16 17 18" SEEDS="42 43 44" \
  OUT="$M4" bash scripts/hisaf/run_v3_matrix.sh

echo "########## [B] 新消融 scn17慢速0.5-0.9 ##########"
MODELS="v4nosup v4noroll v4noattn" SCENARIOS="17" SEEDS="42 43 44" \
  SPEED_MIN=0.50 SPEED_MAX=0.90 \
  OUT="$SLOW" bash scripts/hisaf/run_v3_matrix.sh

echo "########## [C] 旗舰种子鲁棒 s43/s44 ##########"
MODELS="v4full43 v4full44" SCENARIOS="16 17 18" SEEDS="42" \
  OUT="$M4" bash scripts/hisaf/run_v3_matrix.sh
MODELS="v4full43 v4full44" SCENARIOS="17" SEEDS="42" \
  SPEED_MIN=0.50 SPEED_MAX=0.90 \
  OUT="$SLOW" bash scripts/hisaf/run_v3_matrix.sh

echo "################ V4 终表: 常速 0.90-1.90 ################"
MODELS="nogoal3 v4full43 v4full44 v4nosup v4noroll v4noattn bevsup3 nosup3 noroll3" \
  SCENARIOS="16 17 18" SEEDS="42 43 44" OUT="$M4" \
  bash scripts/hisaf/run_v3_matrix.sh | tail -50

echo "################ V4 终表: scn17 慢速 0.50-0.90 ################"
MODELS="nogoal3 v4full43 v4full44 v4nosup v4noroll v4noattn bevsup3 noroll3" \
  SCENARIOS="17" SEEDS="42 43 44" \
  SPEED_MIN=0.50 SPEED_MAX=0.90 OUT="$SLOW" \
  bash scripts/hisaf/run_v3_matrix.sh | tail -20
