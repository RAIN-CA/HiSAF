#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


METRIC_SUFFIXES = {
    "episode/reached_goal_rate": "reached_goal_rate",
    "episode/collision_rate": "collision_rate",
    "episode/out_of_road_rate": "out_of_road_rate",
    "episode/fall_rate": "fall_rate",
    "episode/timeout_rate": "timeout_rate",
    "episode/mean_goal_dist_on_done": "mean_goal_dist_on_done",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--total-iters", type=int, required=True)
    p.add_argument("--out", default="")
    p.add_argument("--window", type=int, default=20)
    return p.parse_args()


def load_scalars(run_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()

    out = {}
    for tag in ea.Tags().get("scalars", []):
        tag_norm = tag.strip()
        for suffix, key in METRIC_SUFFIXES.items():
            if tag_norm.endswith(suffix):
                events = ea.Scalars(tag)
                out[key] = [(int(e.step), float(e.value)) for e in events]
                out[key].sort(key=lambda x: x[0])
                break

    return out


def infer_scale(metrics: dict[str, list[tuple[int, float]]], total_iters: int):
    max_step = 0
    for series in metrics.values():
        if series:
            max_step = max(max_step, series[-1][0])
    if total_iters <= 0:
        return 1.0
    return max_step / float(total_iters)


def nearest_at_or_before(series, step):
    if not series:
        return None
    best = series[0]
    for item in series:
        if item[0] <= step:
            best = item
        else:
            break
    return best


def score(row):
    return (
        row.get("reached_goal_rate", 0.0)
        - row.get("collision_rate", 0.0)
        - 1.5 * row.get("out_of_road_rate", 0.0)
        - row.get("fall_rate", 0.0)
        - 0.5 * row.get("timeout_rate", 0.0)
        - 0.05 * row.get("mean_goal_dist_on_done", 0.0)
    )


def moving_average(values, window):
    if not values:
        return []
    out = []
    acc = 0.0
    q = []
    for v in values:
        q.append(v)
        acc += v
        if len(q) > window:
            acc -= q.pop(0)
        out.append(acc / len(q))
    return out


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()

    metrics = load_scalars(run_dir)
    if not metrics:
        raise SystemExit(f"No episode metrics found in {run_dir}")

    scale = infer_scale(metrics, args.total_iters)

    # Use all scalar steps from reached_goal_rate if available, otherwise union all.
    if "reached_goal_rate" in metrics:
        steps = [s for s, _ in metrics["reached_goal_rate"]]
    else:
        steps = sorted({s for series in metrics.values() for s, _ in series})

    rows = []
    for step in steps:
        it = step / scale if scale > 0 else step
        row = {"step": step, "approx_iter": it}

        for key, series in metrics.items():
            got = nearest_at_or_before(series, step)
            row[key] = got[1] if got is not None else float("nan")

        row["score"] = score(row)
        rows.append(row)

    # Add moving average score for easier trend reading.
    ma = moving_average([r["score"] for r in rows], args.window)
    for r, v in zip(rows, ma):
        r[f"score_ma{args.window}"] = v

    out_path = Path(args.out) if args.out else run_dir / "hisaf_episode_metrics.csv"
    fieldnames = [
        "step",
        "approx_iter",
        "reached_goal_rate",
        "collision_rate",
        "out_of_road_rate",
        "fall_rate",
        "timeout_rate",
        "mean_goal_dist_on_done",
        "score",
        f"score_ma{args.window}",
    ]

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    best = max(rows, key=lambda r: r["score"])
    best_ma = max(rows, key=lambda r: r[f"score_ma{args.window}"])

    print(f"RUN_DIR={run_dir}")
    print(f"CSV={out_path}")
    print(f"scale_step_per_iter={scale:.6f}")
    print()
    print("[best raw score]")
    for k in fieldnames:
        print(f"{k}: {best.get(k)}")
    print()
    print(f"[best moving-average score window={args.window}]")
    for k in fieldnames:
        print(f"{k}: {best_ma.get(k)}")

    print()
    print("[last row]")
    for k in fieldnames:
        print(f"{k}: {rows[-1].get(k)}")


if __name__ == "__main__":
    main()
