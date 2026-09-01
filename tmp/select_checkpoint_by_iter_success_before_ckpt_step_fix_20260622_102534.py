#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from bisect import bisect_right
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--max-iter", type=int, required=True)
    p.add_argument(
        "--total-iters",
        type=int,
        default=None,
        help="Total training iterations for the run. If omitted, inferred from run dir name like *_10000iter*.",
    )
    return p.parse_args()


def ckpt_iter(path: Path) -> int | None:
    name = path.name
    for pat in [
        r"agent_(\d+)\.pt$",
        r"model_(\d+)\.pt$",
        r"checkpoint_(\d+)\.pt$",
        r"_(\d+)\.pt$",
    ]:
        m = re.search(pat, name)
        if m:
            return int(m.group(1))
    return None


def infer_total_iters_from_run_name(run_dir: Path) -> int | None:
    name = run_dir.name

    # Prefer the last explicit "<number>iter" token in the run name.
    matches = re.findall(r"(\d+)iter", name)
    if matches:
        return int(matches[-1])

    # Fallback: sometimes suffix names include "..._10000iter_2048env".
    m = re.search(r"_(\d+)_?iterations?", name)
    if m:
        return int(m.group(1))

    return None


def collect_all_checkpoints(run_dir: Path):
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.exists():
        return []

    items = []
    for p in ckpt_dir.glob("*.pt"):
        it = ckpt_iter(p)
        if it is not None:
            items.append((it, p))

    items.sort(key=lambda x: x[0])
    return items


def filter_checkpoints_by_max_iter(items, max_iter: int):
    return [(it, path) for it, path in items if it <= max_iter]


def load_scalar_tags(run_dir: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:
        print(f"[WARN] TensorBoard EventAccumulator unavailable: {e}", file=sys.stderr)
        return {}

    try:
        ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        ea.Reload()
    except Exception as e:
        print(f"[WARN] Could not read TensorBoard events: {e}", file=sys.stderr)
        return {}

    wanted_suffixes = {
        "episode/reached_goal_rate": "reached",
        "episode/collision_rate": "collision",
        "episode/out_of_road_rate": "out_of_road",
        "episode/fall_rate": "fall",
        "episode/timeout_rate": "timeout",
        "episode/mean_goal_dist_on_done": "goal_dist",
    }

    out: dict[str, list[tuple[int, float]]] = {}
    for tag in ea.Tags().get("scalars", []):
        normalized = tag.strip()
        matched_key = None

        for suffix, key in wanted_suffixes.items():
            if normalized.endswith(suffix):
                matched_key = key
                break

        if matched_key is None:
            continue

        try:
            events = ea.Scalars(tag)
        except Exception:
            continue

        vals = [(int(e.step), float(e.value)) for e in events]
        vals.sort(key=lambda x: x[0])

        if vals:
            out[matched_key] = vals
            print(
                f"[metric] {matched_key}: tag='{tag}', n={len(vals)}, "
                f"first_step={vals[0][0]}, last_step={vals[-1][0]}",
                file=sys.stderr,
            )

    return out


def nearest_value_at_or_before(series: list[tuple[int, float]], target_step: int):
    if not series:
        return None

    steps = [s for s, _ in series]
    idx = bisect_right(steps, target_step) - 1

    if idx < 0:
        idx = 0

    return series[idx]


def infer_step_scale(run_dir: Path, metrics, total_iters: int | None):
    max_scalar_step = 0
    for series in metrics.values():
        if series:
            max_scalar_step = max(max_scalar_step, series[-1][0])

    if max_scalar_step <= 0:
        return 1.0, None, max_scalar_step

    resolved_total_iters = total_iters
    if resolved_total_iters is None:
        resolved_total_iters = infer_total_iters_from_run_name(run_dir)

    if resolved_total_iters is not None and resolved_total_iters > 0:
        return max_scalar_step / float(resolved_total_iters), resolved_total_iters, max_scalar_step

    return 1.0, None, max_scalar_step


def score_for_iter(it: int, metrics, step_scale: float):
    target_step = int(round(it * step_scale))

    vals = {}
    scalar_steps = {}

    for key, series in metrics.items():
        got = nearest_value_at_or_before(series, target_step)
        if got is None:
            continue

        step, val = got
        vals[key] = val
        scalar_steps[key] = step

    if "reached" not in vals:
        return None

    reached = vals.get("reached", 0.0)
    collision = vals.get("collision", 0.0)
    out_of_road = vals.get("out_of_road", 0.0)
    fall = vals.get("fall", 0.0)
    timeout = vals.get("timeout", 0.0)
    goal_dist = vals.get("goal_dist", 0.0)

    score = (
        reached
        - collision
        - 1.5 * out_of_road
        - fall
        - 0.5 * timeout
        - 0.05 * goal_dist
    )

    return score, vals, scalar_steps, target_step


def main():
    args = parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    max_iter = int(args.max_iter)

    all_candidates = collect_all_checkpoints(run_dir)
    candidates = filter_checkpoints_by_max_iter(all_candidates, max_iter)

    if not candidates:
        print(f"[ERROR] No numeric checkpoint <= {max_iter} found under {run_dir / 'checkpoints'}", file=sys.stderr)
        sys.exit(2)

    metrics = load_scalar_tags(run_dir)

    if not metrics:
        it, path = candidates[-1]
        print(str(path))
        print(
            f"[select_checkpoint] no episode metrics found; fallback latest <= {max_iter}: {path} iter={it}",
            file=sys.stderr,
        )
        return

    step_scale, resolved_total_iters, max_scalar_step = infer_step_scale(run_dir, metrics, args.total_iters)

    print(
        f"[select_checkpoint] scalar_step_scale={step_scale:.6f} "
        f"total_iters={resolved_total_iters} max_scalar_step={max_scalar_step}",
        file=sys.stderr,
    )

    best = None

    for it, path in candidates:
        item = score_for_iter(it, metrics, step_scale)
        if item is None:
            continue

        score, vals, scalar_steps, target_step = item
        candidate = (score, it, path, vals, scalar_steps, target_step)

        if best is None or score > best[0] or (score == best[0] and it > best[1]):
            best = candidate

    if best is None:
        it, path = candidates[-1]
        print(str(path))
        print(
            f"[select_checkpoint] no usable metrics found; fallback latest <= {max_iter}: {path} iter={it}",
            file=sys.stderr,
        )
        return

    score, it, path, vals, scalar_steps, target_step = best

    print(str(path))
    print(
        "[select_checkpoint] "
        f"selected={path} iter={it} score={score:.6f} target_scalar_step={target_step} "
        f"vals={vals} scalar_steps={scalar_steps}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
