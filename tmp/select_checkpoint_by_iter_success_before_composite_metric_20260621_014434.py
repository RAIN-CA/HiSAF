#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--max-iter", type=int, required=True)
    p.add_argument("--metric-regex", default=r"(?i)(success|goal|reached)")
    p.add_argument("--prefer-best-name", action="store_true")
    return p.parse_args()

def ckpt_iter(path: Path) -> int | None:
    name = path.name
    patterns = [
        r"agent_(\d+)\.pt$",
        r"model_(\d+)\.pt$",
        r"checkpoint_(\d+)\.pt$",
        r"_(\d+)\.pt$",
    ]
    for pat in patterns:
        m = re.search(pat, name)
        if m:
            return int(m.group(1))
    return None

def collect_checkpoints(run_dir: Path, max_iter: int):
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.exists():
        return []

    items = []
    for p in ckpt_dir.glob("*.pt"):
        it = ckpt_iter(p)
        if it is not None and it <= max_iter:
            items.append((it, p))

    items.sort(key=lambda x: x[0])
    return items

def read_success_from_tensorboard(run_dir: Path, metric_regex: str):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return {}

    metric_re = re.compile(metric_regex)
    scores_by_iter = {}

    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return {}

    try:
        ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
    except Exception:
        return {}

    matched_tags = [t for t in tags if metric_re.search(t)]
    if not matched_tags:
        return {}

    # Prefer explicit success tags over broader goal/reached tags.
    matched_tags.sort(key=lambda t: (0 if re.search(r"(?i)success", t) else 1, len(t)))

    for tag in matched_tags:
        try:
            events = ea.Scalars(tag)
        except Exception:
            continue

        for e in events:
            step = int(e.step)
            val = float(e.value)

            # Many logs use training timestep rather than checkpoint iteration.
            # We keep raw step, and later map checkpoint iter to nearest <= step if possible.
            if step not in scores_by_iter or val > scores_by_iter[step][0]:
                scores_by_iter[step] = (val, tag)

    return scores_by_iter

def select_by_success(candidates, scores_by_iter):
    if not candidates:
        return None

    if not scores_by_iter:
        return None

    score_steps = sorted(scores_by_iter.keys())
    best = None

    for it, path in candidates:
        # Direct match first.
        if it in scores_by_iter:
            val, tag = scores_by_iter[it]
            item = (val, it, path, tag, it)
        else:
            # Fallback: nearest logged scalar step <= checkpoint iter.
            prev_steps = [s for s in score_steps if s <= it]
            if not prev_steps:
                continue
            s = prev_steps[-1]
            val, tag = scores_by_iter[s]
            item = (val, it, path, tag, s)

        if best is None or item[0] > best[0] or (item[0] == best[0] and item[1] > best[1]):
            best = item

    return best

def main():
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    max_iter = int(args.max_iter)

    candidates = collect_checkpoints(run_dir, max_iter)

    if not candidates:
        print(f"[ERROR] No numeric checkpoint <= {max_iter} found under {run_dir / 'checkpoints'}", file=sys.stderr)
        sys.exit(2)

    scores = read_success_from_tensorboard(run_dir, args.metric_regex)
    best = select_by_success(candidates, scores)

    if best is not None:
        val, it, path, tag, scalar_step = best
        print(str(path))
        print(
            f"[select_checkpoint] selected={path} iter={it} metric={tag} score={val:.6f} scalar_step={scalar_step}",
            file=sys.stderr,
        )
        return

    # Fallback: latest checkpoint <= max_iter.
    it, path = candidates[-1]
    print(str(path))
    print(
        f"[select_checkpoint] no success metric found; fallback latest <= {max_iter}: {path} iter={it}",
        file=sys.stderr,
    )

if __name__ == "__main__":
    main()
