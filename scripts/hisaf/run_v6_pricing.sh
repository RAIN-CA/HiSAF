# V6 定价实验 (无shebang, bash 调用): token源 {zero, oracle} x 三场景 x 三评估种子
# learned 基线复用已有 v6 矩阵目录, 通过 LEARNED_DIR 传入:
#   LEARNED_DIR=outputs/v6_eval/matrix_XXXX bash scripts/hisaf/run_v6_pricing.sh
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
LEARNED_DIR="${LEARNED_DIR:?请传入 LEARNED_DIR=已完成的v6矩阵目录}"
[ -d "$LEARNED_DIR/json" ] || { echo "[ABORT] LEARNED_DIR 无效: $LEARNED_DIR"; exit 1; }
SCN="${SCENARIOS:-16 17 18}"
SDS="${SEEDS:-42 43 44}"

echo "########## token_source=zero (评估时掐断预测通道) ##########"
( export TOKEN_SOURCE=zero
  OUT="outputs/v6_eval/pricing_zero" SCENARIOS="$SCN" SEEDS="$SDS" bash scripts/hisaf/run_v6_matrix.sh )

echo "########## token_source=oracle (真值图喂通道, 上界) ##########"
( export TOKEN_SOURCE=oracle HISAF_EVAL_ORACLE_HOOK=1
  OUT="outputs/v6_eval/pricing_oracle" SCENARIOS="$SCN" SEEDS="$SDS" bash scripts/hisaf/run_v6_matrix.sh )

python3 - "$LEARNED_DIR" "$SDS" "$SCN" << 'PY'
import json, os, sys, statistics
learned = sys.argv[1]; seeds = sys.argv[2].split(); scns = sys.argv[3].split()
rows = [("learned(默认)", learned), ("zero(通道掐断)", "outputs/v6_eval/pricing_zero"), ("oracle(真值上界)", "outputs/v6_eval/pricing_oracle")]
def agg(root, scn):
    su=[]; co=[]; oo=[]; fa=[]
    for s in seeds:
        f = os.path.join(root, "json", f"v6full_scn{scn}_seed{s}.json")
        try:
            d = json.load(open(f)); dc = max(d.get("done_count", 0), 1)
            su.append(d.get("success_count", 0)/dc*100); co.append(d.get("collision_count", 0)/dc*100)
            oo.append(d.get("out_of_road_count", 0)/dc*100); fa.append(d.get("fall_count", 0)/dc*100)
        except Exception:
            pass
    return su, co, oo, fa
print("\n===== V6 定价表: 同一ckpt, 仅切换预测通道内容 =====")
for scn in scns:
    print(f"\n-- scn{scn} --")
    print(f"{'source':<18} {'succ%':>12} {'coll%':>12} {'OOR%':>7} {'allfail%':>9}")
    for label, root in rows:
        su, co, oo, fa = agg(root, scn)
        if len(su) == 0:
            print(f"{label:<18} (无数据)"); continue
        ms = statistics.mean(su); mc = statistics.mean(co)
        sds = statistics.stdev(su) if len(su) > 1 else 0.0
        sdc = statistics.stdev(co) if len(co) > 1 else 0.0
        af = mc + statistics.mean(oo) + statistics.mean(fa)
        print(f"{label:<18} {ms:>6.1f}+/-{sds:>4.1f} {mc:>6.1f}+/-{sdc:>4.1f} {statistics.mean(oo):>6.1f} {af:>8.1f}")
PY
