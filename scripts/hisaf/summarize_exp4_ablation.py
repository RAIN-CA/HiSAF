#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


from hisaf.paths import HISAF_ROOT as ROOT


def read_config(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text(errors="ignore").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def get(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return ""


def to_float(v: str) -> float | None:
    try:
        return float(v)
    except Exception:
        return None


def pct(v: str) -> str:
    x = to_float(v)
    if x is None:
        return v
    return f"{x * 100:.2f}%"


def pp(v: float | None) -> str:
    if v is None:
        return ""
    return f"{v * 100:+.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", default="outputs/eval_suites")
    parser.add_argument("--pattern", default="suite_*_exp4_ablation_*")
    parser.add_argument("--output-dir", default="outputs/exp4_ablation")
    parser.add_argument("--baseline-label", default="final8000")
    args = parser.parse_args()

    suite_root = ROOT / args.suite_root
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for suite in sorted(suite_root.glob(args.pattern), key=lambda p: p.stat().st_mtime):
        cfg = read_config(suite / "run_config.txt")
        for r in read_csv(suite / "aggregate_summary.csv"):
            label = cfg.get("exp4_label") or get(r, "label", "model")
            rows.append({
                "group": cfg.get("exp4_group", ""),
                "label": label,
                "model_type": cfg.get("model_type", ""),
                "task": cfg.get("task", ""),
                "scenarios": cfg.get("scenarios", ""),
                "success": get(r, "mean_success_across_scenarios", "success_rate_mean"),
                "goal_reach_success": get(r, "mean_goal_reach_success_across_scenarios", "goal_reach_success_rate_per_done"),
                "collision": get(r, "mean_collision_across_scenarios", "collision_rate_mean"),
                "raw_out_of_road": get(r, "mean_out_of_road_across_scenarios", "out_of_road_rate_mean"),
                "fall": get(r, "mean_fall_across_scenarios", "fall_rate_mean"),
                "reward": get(r, "mean_reward_across_scenarios", "reward_mean"),
                "suite": suite.name,
            })

    if not rows:
        raise SystemExit("[ERROR] no Exp4 ablation results found")

    baseline = {}
    for r in rows:
        if r["label"] == args.baseline_label:
            baseline[r["group"]] = r

    for r in rows:
        b = baseline.get(r["group"])
        if not b:
            r["success_delta_pp"] = ""
            r["collision_delta_pp"] = ""
            r["reward_delta"] = ""
            continue
        s, bs = to_float(r["success"]), to_float(b["success"])
        c, bc = to_float(r["collision"]), to_float(b["collision"])
        rw, brw = to_float(r["reward"]), to_float(b["reward"])
        r["success_delta_pp"] = pp(None if s is None or bs is None else s - bs)
        r["collision_delta_pp"] = pp(None if c is None or bc is None else c - bc)
        r["reward_delta"] = "" if rw is None or brw is None else f"{rw - brw:+.6f}"

    fields = [
        "group", "label", "model_type", "task", "scenarios",
        "success", "goal_reach_success", "collision", "raw_out_of_road", "fall", "reward",
        "success_delta_pp", "collision_delta_pp", "reward_delta", "suite",
    ]

    csv_path = out_dir / "exp4_ablation_summary_latest.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    order = {
        "final8000": 0,
        "ablation_configurable_full": 1,
        "ablation_no_velocity_token": 2,
        "ablation_no_future_rollout": 3,
        "ablation_no_goal_cross_attn_decoder": 4,
        "ablation_no_velocity_token_no_future_rollout": 5,
    }

    md_path = out_dir / "exp4_ablation_summary_latest.md"
    lines = [
        "# Exp.4 Model Ablation Summary",
        "",
        f"Baseline label: `{args.baseline_label}`",
        "",
        "| group | model | success | Δsucc pp | collision | Δcoll pp | raw_offroad | fall | reward | Δreward |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in sorted(rows, key=lambda x: (x["group"], order.get(x["label"], 99), x["label"])):
        lines.append(
            f"| {r['group']} | {r['label']} | {pct(r['success'])} | {r['success_delta_pp']} | "
            f"{pct(r['collision'])} | {r['collision_delta_pp']} | {pct(r['raw_out_of_road'])} | "
            f"{pct(r['fall'])} | {r['reward']} | {r['reward_delta']} |"
        )

    lines += ["", "## Suites", "", "| group | model | suite |", "|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["group"], order.get(x["label"], 99), x["label"])):
        lines.append(f"| {r['group']} | {r['label']} | {r['suite']} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] wrote", md_path)
    print("[OK] wrote", csv_path)


if __name__ == "__main__":
    main()
