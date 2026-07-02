#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _x_column(df: pd.DataFrame) -> str:
    if "iteration" in df.columns:
        return "iteration"
    if "step" in df.columns:
        return "step"
    raise RuntimeError("CSV must contain iteration or step column")


def _plot_total(metrics_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    x = _x_column(df)
    if "reward_mean" not in df.columns:
        return

    fig = plt.figure(figsize=(10, 5))
    plt.plot(df[x], df["reward_mean"], label="reward_mean")
    if "reward_min" in df.columns:
        plt.plot(df[x], df["reward_min"], label="reward_min")
    if "reward_max" in df.columns:
        plt.plot(df[x], df["reward_max"], label="reward_max")
    plt.xlabel("Training iteration" if x == "iteration" else "Metric step")
    plt.ylabel("Reward")
    plt.title("HiSAF reward dynamics by training iteration")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "reward_total_by_iteration.png", dpi=180)
    plt.close(fig)


def _plot_key_rates(metrics_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    x = _x_column(df)
    cols = [
        "observe_but_not_interact_rate",
        "interaction_zone_rate",
        "danger_zone_rate",
        "near_danger_rate",
        "far_lateral_action_rate",
    ]
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return

    fig = plt.figure(figsize=(10, 5))
    for col in existing:
        plt.plot(df[x], df[col], label=col)
    plt.xlabel("Training iteration" if x == "iteration" else "Metric step")
    plt.ylabel("Rate")
    plt.title("HiSAF interaction-zone rates by training iteration")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "interaction_rates_by_iteration.png", dpi=180)
    plt.close(fig)


def _plot_env_rewards(reward_env_csv: Path, out_dir: Path, max_sample_envs: int = 32) -> None:
    if not reward_env_csv.exists():
        return

    df = pd.read_csv(reward_env_csv)
    x = _x_column(df)
    env_cols = [c for c in df.columns if c.startswith("env_")]
    if not env_cols:
        return

    sample_cols = env_cols[:max_sample_envs]

    fig = plt.figure(figsize=(12, 6))
    for col in sample_cols:
        plt.plot(df[x], df[col], linewidth=0.8, alpha=0.65)
    plt.xlabel("Training iteration" if x == "iteration" else "Metric step")
    plt.ylabel("Mean reward per iteration")
    plt.title(f"Sampled per-environment reward by training iteration ({len(sample_cols)} envs)")
    plt.tight_layout()
    fig.savefig(out_dir / "reward_per_env_sample_by_iteration.png", dpi=180)
    plt.close(fig)

    values = df[env_cols].to_numpy(dtype=float).T
    fig = plt.figure(figsize=(14, 7))
    plt.imshow(values, aspect="auto", interpolation="nearest")
    plt.xlabel("Iteration sample index")
    plt.ylabel("Environment id")
    plt.title(f"Per-environment reward heatmap by training iteration ({len(env_cols)} envs)")
    plt.colorbar(label="Mean reward per iteration")
    plt.tight_layout()
    fig.savefig(out_dir / "reward_per_env_heatmap_by_iteration.png", dpi=180)
    plt.close(fig)



def _plot_success_failure(metrics_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    x = _x_column(df)
    cols = [
        "success_rate",
        "collision_done_rate",
        "out_of_road_done_rate",
        "timeout_done_rate",
        "fall_done_rate",
    ]
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return

    fig = plt.figure(figsize=(10, 5))
    for col in existing:
        plt.plot(df[x], df[col], label=col)
    plt.xlabel("Training iteration" if x == "iteration" else "Metric step")
    plt.ylabel("Done-normalized rate")
    plt.title("HiSAF success and failure rates by training iteration")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "success_failure_by_iteration.png", dpi=180)
    plt.close(fig)


def _plot_reward_distribution(metrics_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    x = _x_column(df)
    cols = ["reward_mean", "reward_p50", "reward_p90", "reward_p99"]
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return

    fig = plt.figure(figsize=(10, 5))
    for col in existing:
        plt.plot(df[x], df[col], label=col)
    plt.xlabel("Training iteration" if x == "iteration" else "Metric step")
    plt.ylabel("Reward")
    plt.title("HiSAF reward distribution by training iteration")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "reward_distribution_by_iteration.png", dpi=180)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--max-sample-envs", type=int, default=32)
    # Backward-compatible no-op flags from previous patch.
    parser.add_argument("--metric-step-plots", action="store_true")
    parser.add_argument("--checkpoint-plots", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    metrics_dir = run_dir / "metrics"
    out_dir = metrics_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = metrics_dir / "hisaf_train_metrics.csv"
    reward_env_csv = metrics_dir / "hisaf_reward_envs.csv"

    if not metrics_csv.exists():
        print(f"[HiSAF] metrics CSV not found: {metrics_csv}")
        return

    _plot_total(metrics_csv, out_dir)
    _plot_key_rates(metrics_csv, out_dir)
    _plot_success_failure(metrics_csv, out_dir)
    _plot_reward_distribution(metrics_csv, out_dir)
    _plot_env_rewards(reward_env_csv, out_dir, args.max_sample_envs)

    print(f"[HiSAF] Iteration-based reward plots written to: {out_dir}")
    for p in sorted(out_dir.glob("*.png")):
        print(f"[HiSAF]   {p}")


if __name__ == "__main__":
    main()
