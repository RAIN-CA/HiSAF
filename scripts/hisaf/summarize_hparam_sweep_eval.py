#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def fnum(row: dict[str, str], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in row and row[key] not in ("", None):
            try:
                return float(row[key])
            except ValueError:
                pass
    return default


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--sweep-manifest", default="outputs/hparam_sweeps/hparam_temporal_h1/manifest.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    suite_dir = (ROOT / args.suite_dir).resolve()
    agg_path = suite_dir / "aggregate_summary.csv"
    if not agg_path.exists():
        raise SystemExit(f"[ERROR] aggregate_summary.csv not found: {agg_path}")

    manifest_path = (ROOT / args.sweep_manifest).resolve()
    hparams = {}
    if manifest_path.exists():
        with manifest_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                hparams[row["run_name"]] = row

    rows = []
    with agg_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("model", row.get("label", ""))
            hp = hparams.get(label, {})
            row["_label"] = label
            row["_history_len"] = hp.get("history_len", "")
            row["_future_steps"] = hp.get("future_steps", "")
            row["_d_model"] = hp.get("d_model", "")
            row["_success"] = fnum(row, "mean_success_across_scenarios", "mean_success", "success_rate_per_done", "success")
            row["_collision"] = fnum(row, "mean_collision_across_scenarios", "mean_collision", "collision_rate_per_done", "collision")
            row["_raw_offroad"] = fnum(row, "mean_out_of_road_across_scenarios", "raw_out_of_road", "raw_out_of_road_rate_per_done", "out_of_road_rate_per_done")
            row["_fall"] = fnum(row, "mean_fall_across_scenarios", "mean_fall", "fall_rate_per_done", "fall")
            row["_reward"] = fnum(row, "mean_reward_across_scenarios", "mean_reward", "reward_mean", "reward")
            rows.append(row)

    rows.sort(
        key=lambda r: (
            -r["_success"],
            r["_collision"],
            r["_raw_offroad"],
            r["_fall"],
            -r["_reward"],
        )
    )

    if not rows:
        raise SystemExit("[ERROR] empty aggregate summary")

    best = rows[0]

    out_path = Path(args.out) if args.out else suite_dir / "hparam_best_summary.md"
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    lines = []
    lines.append("# HiSAF Hparam Sweep Best Model Summary")
    lines.append("")
    lines.append("## Ranking rule")
    lines.append("")
    lines.append("1. Higher `mean_success`")
    lines.append("2. Lower `mean_collision`")
    lines.append("3. Lower `raw_out_of_road`")
    lines.append("4. Lower `mean_fall`")
    lines.append("5. Higher `mean_reward`")
    lines.append("")
    lines.append("## Best model")
    lines.append("")
    lines.append(f"- label: `{best['_label']}`")
    lines.append(f"- history_len: `{best['_history_len']}`")
    lines.append(f"- future_steps: `{best['_future_steps']}`")
    lines.append(f"- d_model: `{best['_d_model']}`")
    lines.append(f"- mean_success: `{fmt_pct(best['_success'])}`")
    lines.append(f"- mean_collision: `{fmt_pct(best['_collision'])}`")
    lines.append(f"- raw_out_of_road: `{fmt_pct(best['_raw_offroad'])}`")
    lines.append(f"- mean_fall: `{fmt_pct(best['_fall'])}`")
    lines.append(f"- mean_reward: `{best['_reward']:.6f}`")
    lines.append("")
    lines.append("## Full ranking")
    lines.append("")
    lines.append("| rank | model | h | f | success | collision | raw_offroad | fall | reward |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rows, start=1):
        lines.append(
            f"| {i} | `{r['_label']}` | {r['_history_len']} | {r['_future_steps']} | "
            f"{fmt_pct(r['_success'])} | {fmt_pct(r['_collision'])} | "
            f"{fmt_pct(r['_raw_offroad'])} | {fmt_pct(r['_fall'])} | {r['_reward']:.6f} |"
        )

    lines.append("")
    lines.append("## Source files")
    lines.append("")
    lines.append(f"- suite_dir: `{suite_dir.relative_to(ROOT)}`")
    lines.append(f"- aggregate_summary: `{agg_path.relative_to(ROOT)}`")
    lines.append(f"- sweep_manifest: `{manifest_path.relative_to(ROOT) if manifest_path.exists() else manifest_path}`")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("============================================================")
    print("[OK] hparam best summary written")
    print("best:", best["_label"])
    print("summary:", out_path)
    print("============================================================")
    print("\n".join(lines[:40]))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
