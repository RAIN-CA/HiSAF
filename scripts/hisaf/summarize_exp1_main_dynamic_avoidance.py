#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/exp1_main_dynamic_avoidance"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_run_config(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.exists():
        return cfg
    for line in path.read_text(errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def pick_suite() -> Path:
    env_suite = os.environ.get("EXP1_SUITE", "").strip()
    if env_suite:
        p = Path(env_suite)
        if p.exists():
            return p
        raise SystemExit(f"[ERROR] EXP1_SUITE does not exist: {p}")

    suites = sorted((ROOT / "outputs/eval_suites").glob("suite_*"), key=lambda p: p.stat().st_mtime)
    candidates: list[Path] = []
    for suite in suites:
        cfg = read_run_config(suite / "run_config.txt")
        if cfg.get("scenarios") == "1,2,3,4,5,6,7,8" and "final8000" in cfg.get("labels", ""):
            candidates.append(suite)
    if not candidates:
        raise SystemExit("[ERROR] no Exp. 1 suite found")
    return candidates[-1]


def get(row: dict[str, str], *keys: str, default: str = "") -> str:
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            return v
    return default


def pct(v: str) -> str:
    try:
        return f"{float(v) * 100:.2f}%"
    except Exception:
        return v


def main() -> None:
    suite = pick_suite()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = read_run_config(suite / "run_config.txt")
    agg_rows = read_csv(suite / "aggregate_summary.csv")
    per_rows = read_csv(suite / "per_scenario_summary.csv")

    if not agg_rows:
        raise SystemExit(f"[ERROR] aggregate_summary.csv not found or empty in {suite}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = OUT_DIR / f"exp1_aggregate_key_metrics_{stamp}.csv"
    out_md = OUT_DIR / f"exp1_summary_{stamp}.md"
    latest_csv = OUT_DIR / "exp1_aggregate_key_metrics_latest.csv"
    latest_md = OUT_DIR / "exp1_summary_latest.md"

    fields = [
        "label",
        "success",
        "goal_reach_success",
        "collision",
        "raw_out_of_road",
        "termination_out_of_road",
        "success_out_of_road",
        "fall",
        "near_danger",
        "danger_zone",
        "mean_reward",
    ]

    compact_rows = []
    for r in agg_rows:
        compact_rows.append(
            {
                "label": get(r, "label", "model"),
                "success": get(r, "mean_success_across_scenarios", "success_rate_mean"),
                "goal_reach_success": get(r, "mean_goal_reach_success_across_scenarios", "goal_reach_success_rate_per_done"),
                "collision": get(r, "mean_collision_across_scenarios", "collision_rate_mean"),
                "raw_out_of_road": get(r, "mean_out_of_road_across_scenarios", "out_of_road_rate_mean"),
                "termination_out_of_road": get(r, "mean_termination_out_of_road_across_scenarios", "termination_out_of_road_rate_per_done"),
                "success_out_of_road": get(r, "mean_success_out_of_road_across_scenarios", "success_out_of_road_rate_per_done"),
                "fall": get(r, "mean_fall_across_scenarios", "fall_rate_mean"),
                "near_danger": get(r, "mean_near_danger_across_scenarios", "near_danger_rate_mean"),
                "danger_zone": get(r, "mean_danger_zone_across_scenarios", "danger_zone_rate_mean"),
                "mean_reward": get(r, "mean_reward_across_scenarios", "reward_mean"),
            }
        )

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(compact_rows)
    latest_csv.write_text(out_csv.read_text(), encoding="utf-8")

    lines = [
        "# Exp. 1 Main Dynamic Avoidance Summary",
        "",
        f"- suite: `{suite}`",
        f"- labels: `{cfg.get('labels', '')}`",
        f"- scenarios: `{cfg.get('scenarios', '')}`",
        f"- num_envs: `{cfg.get('num_envs', '')}`",
        f"- steps: `{cfg.get('steps', '')}`",
        f"- rounds: `{cfg.get('rounds', '')}`",
        "",
        "## Aggregate key metrics",
        "",
        "| model | success | goal_reach | collision | raw_offroad | termination_offroad | fall | near_danger | danger_zone | reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in compact_rows:
        lines.append(
            f"| {r['label']} | {pct(r['success'])} | {pct(r['goal_reach_success'])} | "
            f"{pct(r['collision'])} | {pct(r['raw_out_of_road'])} | {pct(r['termination_out_of_road'])} | "
            f"{pct(r['fall'])} | {pct(r['near_danger'])} | {pct(r['danger_zone'])} | {r['mean_reward']} |"
        )

    if per_rows:
        lines.extend(
            [
                "",
                "## Per-scenario file",
                "",
                f"- `{suite / 'per_scenario_summary.csv'}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation anchor",
            "",
            "- Exp. 1 is the baseline table for the original dynamic avoidance task.",
            "- Later DynamicTransfer, action-hold, and temporal-degradation results should be compared against this table.",
            "- If an ablation checkpoint is missing, train it first or treat it as pending rather than forcing a failed eval.",
            "",
        ]
    )

    out_md.write_text("\n".join(lines), encoding="utf-8")
    latest_md.write_text(out_md.read_text(), encoding="utf-8")

    print("[OK] summarized suite:", suite)
    print("[OK] wrote:", latest_md)
    print("[OK] wrote:", latest_csv)


if __name__ == "__main__":
    main()
