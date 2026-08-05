"""聚合eval_reasan.sh产出的(scenario, round)全部JSON结果。
每个场景先跨轮次算均值,再汇总成整体统计,呼应cached_eval_suite.py
自己的rounds设计意图(用多轮不同种子降低单轮随机性的影响)。"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out_root", type=str, required=True)
args = parser.parse_args()

out_root = Path(args.out_root)
json_dir = out_root / "json"

rows = []
for p in sorted(json_dir.glob("scenario_*_round_*.json")):
    with p.open() as f:
        rows.append(json.load(f))

if not rows:
    raise SystemExit("[ERROR] 没有找到任何scenario_*_round_*.json结果文件")

by_scenario = defaultdict(list)
for r in rows:
    by_scenario[r["scenario"]].append(r)


def mean(vals):
    return sum(vals) / max(len(vals), 1)


per_scenario_agg = {}
for scenario, rs in sorted(by_scenario.items()):
    per_scenario_agg[scenario] = {
        "scenario_name": rs[0]["scenario_name"],
        "num_rounds": len(rs),
        "total_done": sum(r["done_count"] for r in rs),
        "success_rate_mean": mean([r["success_rate_per_done"] for r in rs]),
        "collision_rate_mean": mean([r["collision_rate_per_done"] for r in rs]),
        "fall_rate_mean": mean([r["fall_rate_per_done"] for r in rs]),
        "timeout_rate_mean": mean([r["timeout_rate_per_done"] for r in rs]),
        "mean_episode_len": mean([r["mean_episode_len"] for r in rs]),
        "reward_mean": mean([r["reward_mean"] for r in rs]),
    }

overall_success = mean([v["success_rate_mean"] for v in per_scenario_agg.values()])
overall_collision = mean([v["collision_rate_mean"] for v in per_scenario_agg.values()])
overall_fall = mean([v["fall_rate_mean"] for v in per_scenario_agg.values()])
overall_timeout = mean([v["timeout_rate_mean"] for v in per_scenario_agg.values()])
total_done_all = sum(v["total_done"] for v in per_scenario_agg.values())

report_path = out_root / "eval_report.md"
with report_path.open("w") as f:
    f.write("# REASAN-in-HiSAF Evaluation Report\n\n")
    f.write(f"- Scenarios: {', '.join(str(s) for s in per_scenario_agg.keys())}\n")
    f.write(f"- Num envs: {rows[0]['num_envs']}\n")
    f.write(f"- Steps per scenario: {rows[0]['steps']}\n")
    f.write(f"- Rounds per scenario: {rows[0].get('num_rounds', len(rows) // len(per_scenario_agg))}\n")
    f.write(f"- Total done count (all rounds, all scenarios): {total_done_all}\n\n")
    f.write("## Aggregate (mean across scenario means)\n\n")
    f.write(f"- Success rate: {overall_success*100:.2f}%\n")
    f.write(f"- Collision rate: {overall_collision*100:.2f}%\n")
    f.write(f"- Fall rate: {overall_fall*100:.2f}%\n")
    f.write(f"- Timeout rate: {overall_timeout*100:.2f}%\n\n")
    f.write("## Per-scenario (mean across rounds)\n\n")
    f.write("| scenario | rounds | total_done | success% | collision% | fall% | timeout% | ep_len | reward |\n")
    f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for scenario, v in sorted(per_scenario_agg.items()):
        f.write(
            f"| {v['scenario_name']} | {v['num_rounds']} | {v['total_done']} "
            f"| {v['success_rate_mean']*100:.1f} | {v['collision_rate_mean']*100:.1f} "
            f"| {v['fall_rate_mean']*100:.1f} | {v['timeout_rate_mean']*100:.1f} "
            f"| {v['mean_episode_len']:.1f} | {v['reward_mean']:.4f} |\n"
        )

print("=" * 60)
print(f"[REASAN-EVAL] 聚合完成: {report_path}")
print("=" * 60)
print(report_path.read_text())
