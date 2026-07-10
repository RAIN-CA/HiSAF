#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path("/home/dion/workplace/HiSAF/hisaf")


def read_config(path: Path) -> dict[str, str]:
    cfg = {}
    if path.exists():
        for line in path.read_text(errors="ignore").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pct(v: str) -> str:
    try:
        return f"{float(v) * 100:.2f}%"
    except Exception:
        return str(v)


def get(row: dict[str, str], *keys: str, default: str = "") -> str:
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            return v
    return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", default="outputs/eval_suites")
    parser.add_argument("--pattern", default="suite_*_exp3_action_hold_*")
    parser.add_argument("--output-dir", default="outputs/exp3_action_hold")
    args = parser.parse_args()

    suite_root = ROOT / args.suite_root
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    suites = sorted(suite_root.glob(args.pattern), key=lambda p: p.stat().st_mtime)

    rows = []
    for suite in suites:
        cfg = read_config(suite / "run_config.txt")
        agg = read_csv(suite / "aggregate_summary.csv")
        for r in agg:
            rows.append({
                "suite": suite.name,
                "group": cfg.get("exp3_group", ""),
                "task": cfg.get("task", ""),
                "scenarios": cfg.get("scenarios", ""),
                "action_hold": cfg.get("action_hold", r.get("action_hold", "")),
                "model": get(r, "label", "model"),
                "success": get(r, "mean_success_across_scenarios", "success_rate_mean"),
                "goal_reach_success": get(r, "mean_goal_reach_success_across_scenarios", "goal_reach_success_rate_per_done"),
                "collision": get(r, "mean_collision_across_scenarios", "collision_rate_mean"),
                "raw_out_of_road": get(r, "mean_out_of_road_across_scenarios", "out_of_road_rate_mean"),
                "fall": get(r, "mean_fall_across_scenarios", "fall_rate_mean"),
                "reward": get(r, "mean_reward_across_scenarios", "reward_mean"),
            })

    if not rows:
        raise SystemExit("[ERROR] no Exp3 action-hold suites found")

    csv_path = out_dir / "exp3_action_hold_summary_latest.csv"
    md_path = out_dir / "exp3_action_hold_summary_latest.md"

    fields = [
        "suite", "group", "task", "scenarios", "action_hold", "model",
        "success", "goal_reach_success", "collision", "raw_out_of_road", "fall", "reward",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Exp.3A Action-hold Summary",
        "",
        "| group | scenarios | hold | model | success | goal_reach | collision | raw_offroad | fall | reward |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in sorted(rows, key=lambda x: (x["group"], int(x["action_hold"] or 1), x["model"])):
        lines.append(
            f"| {r['group']} | {r['scenarios']} | {r['action_hold']} | {r['model']} | "
            f"{pct(r['success'])} | {pct(r['goal_reach_success'])} | {pct(r['collision'])} | "
            f"{pct(r['raw_out_of_road'])} | {pct(r['fall'])} | {r['reward']} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] wrote:", md_path)
    print("[OK] wrote:", csv_path)


if __name__ == "__main__":
    main()
