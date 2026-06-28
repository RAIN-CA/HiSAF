#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


METRIC_KEYS = {
    "reached": "episode/reached_goal_rate",
    "collision": "episode/collision_rate",
    "out_of_road": "episode/out_of_road_rate",
    "fall": "episode/fall_rate",
    "timeout": "episode/timeout_rate",
    "goal_dist": "episode/mean_goal_dist_on_done",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--max-iter", type=int, required=True)
    p.add_argument("--total-iters", type=int, default=0)
    p.add_argument("--mode", choices=["safety", "task"], default="safety")
    p.add_argument("--min-iter", type=float, default=100.0)
    return p.parse_args()


def infer_total_iters_from_run_name(run_dir: Path) -> int | None:
    matches = re.findall(r"(\d+)iter", run_dir.name)
    if not matches:
        return None
    return int(matches[-1])


def load_scalars(run_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()

    metrics = {}
    tags = ea.Tags().get("scalars", [])

    for key, suffix in METRIC_KEYS.items():
        found = None
        for tag in tags:
            if tag.strip().endswith(suffix):
                found = tag
                break
        if found is None:
            continue

        events = ea.Scalars(found)
        series = [(int(e.step), float(e.value)) for e in events]
        series.sort(key=lambda x: x[0])
        metrics[key] = series

        if series:
            print(
                f"[metric] {key}: tag='{found}', n={len(series)}, "
                f"first_step={series[0][0]}, last_step={series[-1][0]}"
            )

    return metrics


def infer_scale(metrics: dict[str, list[tuple[int, float]]], total_iters: int) -> float:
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


def score(vals: dict[str, float], mode: str) -> float:
    reached = vals.get("reached", 0.0)
    collision = vals.get("collision", 0.0)
    out = vals.get("out_of_road", 0.0)
    fall = vals.get("fall", 0.0)
    timeout = vals.get("timeout", 0.0)
    dist = vals.get("goal_dist", 0.0)

    if mode == "task":
        return (
            2.0 * reached
            - 1.0 * collision
            - 0.8 * out
            - 1.0 * fall
            - 0.3 * timeout
            - 0.08 * dist
        )

    return (
        reached
        - collision
        - 1.5 * out
        - fall
        - 0.5 * timeout
        - 0.05 * dist
    )


def ckpt_step(path: Path) -> int | None:
    m = re.match(r"agent_(\d+)\.pt$", path.name)
    if not m:
        return None
    return int(m.group(1))


def find_checkpoint_for_scalar_step(run_dir: Path, target_scalar_step: int) -> tuple[Path, int]:
    ckpt_dir = run_dir / "checkpoints"
    candidates = []
    for p in ckpt_dir.glob("agent_*.pt"):
        step = ckpt_step(p)
        if step is None:
            continue
        if step <= target_scalar_step:
            candidates.append((step, p))

    if not candidates:
        best = ckpt_dir / "best_agent.pt"
        if best.exists():
            return best, -1
        raise SystemExit(f"No checkpoint found in {ckpt_dir}")

    step, path = max(candidates, key=lambda x: x[0])
    return path, step


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()

    total_iters = args.total_iters or infer_total_iters_from_run_name(run_dir) or args.max_iter
    metrics = load_scalars(run_dir)
    if not metrics:
        raise SystemExit(f"No metrics found in {run_dir}")

    scale = infer_scale(metrics, total_iters)
    max_scalar_step = max(series[-1][0] for series in metrics.values() if series)
    max_allowed_scalar_step = int(round(args.max_iter * scale))
    min_allowed_scalar_step = int(round(args.min_iter * scale))

    print(
        f"[select_checkpoint] scalar_step_scale={scale:.6f} "
        f"total_iters={total_iters} max_scalar_step={max_scalar_step} "
        f"min_allowed_scalar_step={min_allowed_scalar_step} "
        f"max_allowed_scalar_step={max_allowed_scalar_step} mode={args.mode}"
    )

    # Candidate metric steps in [min_iter, max_iter].
    # Very early episode metrics are often incomplete / artificial and should
    # not be used for checkpoint selection.
    candidate_steps = sorted(
        s for s, _ in metrics.get("reached", next(iter(metrics.values())))
        if min_allowed_scalar_step <= s <= max_allowed_scalar_step
    )
    if not candidate_steps:
        fallback_step = min(max_allowed_scalar_step, max_scalar_step)
        fallback_step = max(fallback_step, min_allowed_scalar_step)
        candidate_steps = [fallback_step]

    best_item = None
    for step in candidate_steps:
        vals = {}
        scalar_steps = {}
        for key, series in metrics.items():
            got = nearest_at_or_before(series, step)
            if got is None:
                continue
            scalar_steps[key] = got[0]
            vals[key] = got[1]

        sc = score(vals, args.mode)
        if best_item is None or sc > best_item["score"]:
            best_item = {
                "score": sc,
                "target_scalar_step": step,
                "vals": vals,
                "scalar_steps": scalar_steps,
            }

    assert best_item is not None

    ckpt, ckpt_s = find_checkpoint_for_scalar_step(run_dir, int(best_item["target_scalar_step"]))
    approx_iter = best_item["target_scalar_step"] / scale if scale > 0 else best_item["target_scalar_step"]

    print(str(ckpt))
    print(
        f"[select_checkpoint] selected={ckpt} "
        f"checkpoint_step={ckpt_s} "
        f"approx_iter={approx_iter:.2f} "
        f"score={best_item['score']:.6f} "
        f"target_scalar_step={best_item['target_scalar_step']} "
        f"vals={best_item['vals']} "
        f"scalar_steps={best_item['scalar_steps']}"
    )


if __name__ == "__main__":
    main()
