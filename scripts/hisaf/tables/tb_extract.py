"""Dump skrl TensorBoard scalars of several training runs to one CSV (for cross-seed learning-curve plots), 2026-09-04.
Usage: python3 tb_extract.py --out /tmp/hisaf_v8/tb_curves.csv label=run_dir [label=run_dir ...] [--tags success,collision,"Total reward (mean)"]
Each row: label, tag, step, value.  Also prints, per label/tag, the mean of the last 10% of points (converged value)."""
import argparse, csv, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", help="label=run_dir")
ap.add_argument("--out", required=True)
ap.add_argument("--tags", default="success,collision,Total reward (mean)")
args = ap.parse_args()
wanted = [t.strip().lower() for t in args.tags.split(",") if t.strip()]
rows, summary = [], []
for spec in args.runs:
    label, run_dir = spec.split("=", 1)
    files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    if not files:
        print(f"[skip] {label}: no event file under {run_dir}")
        continue
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    tags = [t for t in acc.Tags().get("scalars", []) if any(w in t.lower() for w in wanted)]
    for t in tags:
        ev = acc.Scalars(t)
        for e in ev:
            rows.append((label, t, e.step, e.value))
        tail = [e.value for e in ev[max(0, int(len(ev) * 0.9)) :]]
        summary.append((label, t, len(ev), sum(tail) / max(len(tail), 1)))
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "tag", "step", "value"])
    w.writerows(rows)
print(f"wrote {len(rows)} rows -> {args.out}")
print(f"{'label':<14} {'tag':<48} {'points':>7} {'last-10% mean':>14}")
for label, t, n, m in summary:
    print(f"{label:<14} {t:<48} {n:>7} {m:>14.4f}")
