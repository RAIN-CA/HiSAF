# V5 延迟轴扫描 (无shebang, bash 调用): hold∈{2,4,8} x scn16/18 x seed42/43/44 x 两模型
# 用法: bash scripts/hisaf/run_v5_hold_sweep.sh
# 汇总时若想并入 hold=1 基线: MATRIX1=outputs/v5_eval/matrix_20260825_173608 bash scripts/hisaf/run_v5_hold_sweep.sh
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
HOLDS="${HOLDS:-2 4 8}"
for H in $HOLDS; do
  echo "########## hold=$H ##########"
  OUT="outputs/v5_eval/hold_${H}" ACTION_HOLD="$H" SCENARIOS="${SCENARIOS:-16 18}" SEEDS="${SEEDS:-42 43 44}" bash scripts/hisaf/run_v5_matrix.sh
done
python3 - "$HOLDS" "${MATRIX1:-}" << 'PY'
import json, os, sys, statistics
holds = sys.argv[1].split()
m1 = sys.argv[2]
def cell(root, m, scn):
    vals = []
    for s in ["42", "43", "44"]:
        f = os.path.join(root, "json", f"{m}_scn{scn}_seed{s}.json")
        try:
            d = json.load(open(f)); dc = max(d.get("done_count", 0), 1)
            vals.append(d.get("collision_count", 0) / dc * 100)
        except Exception:
            pass
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals)) if vals else (None, None, 0)
rows = []
if m1:
    rows.append(("1", m1))
for h in holds:
    rows.append((h, f"outputs/v5_eval/hold_{h}"))
print("\n===== 延迟轴: collision% (v5full vs v5noroll, gap=noroll-full) =====")
for scn in ["16", "18"]:
    print(f"\n-- scn{scn} --")
    print(f"{'hold':>5} {'v5full':>14} {'v5noroll':>14} {'gap':>7}")
    for h, root in rows:
        a = cell(root, "v5full", scn)
        b = cell(root, "v5noroll", scn)
        if a[0] is None or b[0] is None:
            print(f"{h:>5} {'(缺数据)':>14}")
            continue
        print(f"{h:>5} {a[0]:>7.1f}+/-{a[1]:>4.1f} {b[0]:>7.1f}+/-{b[1]:>4.1f} {b[0]-a[0]:>+7.1f}")
PY
