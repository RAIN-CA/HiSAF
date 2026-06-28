#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


KEY_METRICS = [
    "reward_mean",
    "goal_dist_mean",
    "obstacle_dist_min",
    "dynamic_active_rate",
    "dynamic_corridor_rate",
    "front_state_rate",
    "rear_state_rate",
    "uncertain_state_rate",
    "danger_zone_rate",
    "target_side_progress_mean",
    "wrong_side_progress_mean",
    "target_side_action_rate",
    "wrong_side_action_rate",
    "cmd_vx_mean",
    "cmd_vy_mean",
    "cmd_wz_abs_mean",
    "heading_error_abs_mean",
    "selected_forward_rate",
    "selected_left_rate",
    "selected_right_rate",
    "selected_stop_rate",
]


def safe_mean(series: pd.Series) -> float:
    if series.empty:
        return float("nan")
    return float(series.mean())


def safe_tail_mean(df: pd.DataFrame, col: str, frac: float) -> float:
    if col not in df.columns or df.empty:
        return float("nan")
    n = max(1, int(len(df) * frac))
    return safe_mean(df[col].tail(n))


def safe_head_mean(df: pd.DataFrame, col: str, frac: float) -> float:
    if col not in df.columns or df.empty:
        return float("nan")
    n = max(1, int(len(df) * frac))
    return safe_mean(df[col].head(n))


def trend(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or len(df) < 2:
        return float("nan")
    return safe_tail_mean(df, col, 0.2) - safe_head_mean(df, col, 0.2)


def verdict_line(name: str, value: bool, detail: str) -> str:
    mark = "PASS" if value else "CHECK"
    return f"[{mark}] {name}: {detail}"


def plot_metric(df: pd.DataFrame, col: str, out_dir: Path) -> None:
    if col not in df.columns:
        return
    fig = plt.figure()
    plt.plot(df["step"], df[col])
    plt.xlabel("step")
    plt.ylabel(col)
    plt.title(col)
    plt.tight_layout()
    fig.savefig(out_dir / f"{col}.png", dpi=160)
    plt.close(fig)


def plot_group(df: pd.DataFrame, cols: list[str], name: str, out_dir: Path) -> None:
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return
    fig = plt.figure()
    for col in existing:
        plt.plot(df["step"], df[col], label=col)
    plt.xlabel("step")
    plt.title(name)
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-dir", default="")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        raise RuntimeError("metrics CSV missing 'step' column")

    summary_rows = []
    for col in KEY_METRICS:
        if col not in df.columns:
            continue
        summary_rows.append({
            "metric": col,
            "first20_mean": safe_head_mean(df, col, 0.2),
            "last20_mean": safe_tail_mean(df, col, 0.2),
            "delta_last20_minus_first20": trend(df, col),
            "overall_mean": safe_mean(df[col]),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    # Compact heuristic checks.
    last = {col: safe_tail_mean(df, col, 0.2) for col in KEY_METRICS if col in df.columns}
    delta = {col: trend(df, col) for col in KEY_METRICS if col in df.columns}

    lines = []
    lines.append("# HiSAF training metrics analysis")
    lines.append("")
    lines.append(f"CSV: {csv_path}")
    if args.run_dir:
        lines.append(f"Run: {args.run_dir}")
    lines.append(f"Rows: {len(df)}")
    lines.append(f"Step range: {int(df['step'].min())} -> {int(df['step'].max())}")
    lines.append("")
    lines.append("## Last-20% means")
    for col in KEY_METRICS:
        if col in last:
            lines.append(f"- {col}: {last[col]:.6f}")
    lines.append("")
    lines.append("## Trend: last20_mean - first20_mean")
    for col in KEY_METRICS:
        if col in delta:
            lines.append(f"- {col}: {delta[col]:.6f}")
    lines.append("")
    lines.append("## Heuristic checks")

    # These are not hard correctness proofs; they flag whether the new design is moving as expected.
    if "heading_error_abs_mean" in last:
        lines.append(verdict_line(
            "goal_heading稳定性",
            last["heading_error_abs_mean"] < 0.9,
            f"last heading_error_abs_mean={last['heading_error_abs_mean']:.3f}; 越低越好",
        ))

    if "cmd_wz_abs_mean" in last:
        lines.append(verdict_line(
            "角速度约束",
            last["cmd_wz_abs_mean"] <= 0.5,
            f"last cmd_wz_abs_mean={last['cmd_wz_abs_mean']:.3f}; 应低于0.5上限",
        ))

    if "danger_zone_rate" in last:
        lines.append(verdict_line(
            "危险区进入率",
            last["danger_zone_rate"] < 0.08,
            f"last danger_zone_rate={last['danger_zone_rate']:.3f}; 越低越说明没有擦边",
        ))

    if "front_state_rate" in last and "rear_state_rate" in last and "uncertain_state_rate" in last:
        total = last["front_state_rate"] + last["rear_state_rate"] + last["uncertain_state_rate"]
        lines.append(verdict_line(
            "time-aware状态覆盖",
            total > 0.01,
            f"front={last['front_state_rate']:.3f}, rear={last['rear_state_rate']:.3f}, uncertain={last['uncertain_state_rate']:.3f}",
        ))

    if "target_side_action_rate" in last and "wrong_side_action_rate" in last:
        lines.append(verdict_line(
            "目标侧动作倾向",
            last["target_side_action_rate"] >= last["wrong_side_action_rate"],
            f"target={last['target_side_action_rate']:.3f}, wrong={last['wrong_side_action_rate']:.3f}",
        ))

    if "selected_left_rate" in last and "selected_right_rate" in last:
        imbalance = abs(last["selected_left_rate"] - last["selected_right_rate"])
        lines.append(verdict_line(
            "左右动作偏置",
            imbalance < 0.45,
            f"left={last['selected_left_rate']:.3f}, right={last['selected_right_rate']:.3f}, imbalance={imbalance:.3f}",
        ))

    if "goal_dist_mean" in delta:
        lines.append(verdict_line(
            "目标距离趋势",
            delta["goal_dist_mean"] <= 0.2,
            f"goal_dist_mean delta={delta['goal_dist_mean']:.3f}; 明显上升可能代表策略变差",
        ))

    (out_dir / "analysis_report.txt").write_text("\n".join(lines) + "\n")

    for col in KEY_METRICS:
        plot_metric(df, col, out_dir)

    plot_group(df, ["front_state_rate", "rear_state_rate", "uncertain_state_rate"], "time_aware_state_rates", out_dir)
    plot_group(df, ["target_side_action_rate", "wrong_side_action_rate"], "target_vs_wrong_side_actions", out_dir)
    plot_group(df, ["selected_left_rate", "selected_right_rate", "selected_forward_rate", "selected_stop_rate"], "action_selection_rates", out_dir)
    plot_group(df, ["danger_zone_rate", "dynamic_corridor_rate"], "dynamic_safety_rates", out_dir)
    plot_group(df, ["cmd_vx_mean", "cmd_vy_mean", "cmd_wz_abs_mean"], "command_means", out_dir)

    print(out_dir / "analysis_report.txt")
    print(out_dir / "metrics_summary.csv")


if __name__ == "__main__":
    main()
