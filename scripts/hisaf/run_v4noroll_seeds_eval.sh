# v4noroll 钢人种子评估链 (无shebang, 请用 bash 调用): 三场景常速 -> scn17慢速 -> 终表
# 幂等: 已有 json 自动跳过; 缺 ckpt 的种子自动跳过
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
M4="outputs/v3_eval/matrix_20260821_200750"
SLOW="outputs/v3_eval/scn17_slowdiag"
AVAIL=""
for s in 43 44; do
  c="outputs/paper_results/v4_noroll_seed${s}/checkpoints/agent_320000_final.pt"
  if [ -f "$c" ]; then AVAIL="$AVAIL v4noroll${s}"; else echo "[SKIP] v4noroll seed${s}: ckpt缺失 $c"; fi
done
AVAIL="${AVAIL# }"
[ -n "$AVAIL" ] || { echo "[ABORT] 无可评估 ckpt"; exit 1; }
echo "########## [A] $AVAIL x scn16/17/18 x seed42/43/44, 常速0.90-1.90 ##########"
MODELS="$AVAIL" SCENARIOS="16 17 18" SEEDS="42 43 44" OUT="$M4" bash scripts/hisaf/run_v3_matrix.sh
echo "########## [B] $AVAIL x scn17 x seed42/43/44, 慢速0.50-0.90 ##########"
MODELS="$AVAIL" SCENARIOS="17" SEEDS="42 43 44" SPEED_MIN=0.50 SPEED_MAX=0.90 OUT="$SLOW" bash scripts/hisaf/run_v3_matrix.sh
echo "########## 修正版终表 ##########"
python3 scripts/hisaf/summarize_v4_final.py | tee "$M4/summary_v4_final_$(date +%Y%m%d_%H%M).txt"
