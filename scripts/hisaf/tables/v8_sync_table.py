"""Synchronised-protocol campaign table (2026-09-05). Scans EVAL_ROOT (default outputs/eval_sync) for
<key>[_...]_matrix_<stamp>/json/<key>_scn<S>_seed<E>.json and builds system x speed-tier tables per scenario.
Dir-name conventions (TAG): tier in {std,fast,vfast}; training seed as _s<N>; REASAN command speed as _spd<X>.
Aggregation: mean over eval seeds per training seed, then mean +- sd over training seeds (n = #training seeds);
systems without training seeds (noadapter/apf/vo/reasan): mean +- sd over eval seeds.
Usage: python3 v8_sync_table.py [--metric success|collision|ttg]"""
import argparse, glob, json, os, re, statistics
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("EVAL_ROOT", "outputs/eval_sync"))
ap.add_argument("--metric", default="success", choices=["success", "collision", "ttg"])
args = ap.parse_args()
TIERS = ["std", "fast", "vfast"]
NAME = {"16": "scn16 diagonal", "17": "scn17 head-on", "18": "scn18 curved"}
cells = defaultdict(list)  # (system, tier, scn, train_seed) -> [values over eval seeds]
for f in sorted(glob.glob(os.path.join(args.root, "*_matrix_*", "json", "*_scn*_seed*.json"))):
    d = os.path.basename(os.path.dirname(os.path.dirname(f)))
    m = re.match(r"(.+?)_scn(\d+)_seed(\d+)\.json$", os.path.basename(f))
    if m is None:
        continue
    key, scn = m.group(1), m.group(2)
    tier = next((t for t in ("vfast", "fast", "std") if re.search(rf"(?:^|_){t}(?:_|$)", d)), "std")
    ms = re.search(r"_s(\d+)(?:_|$)", d)
    tseed = ms.group(1) if ms else "-"
    sp = re.search(r"_spd([0-9.]+)", d)
    system = f"{key}@{sp.group(1)}" if sp else key
    try:
        j = json.load(open(f))
    except Exception:
        continue
    dc = max(float(j.get("done_count", 0)), 1.0)
    if args.metric == "success":
        v = j.get("success_count", 0) / dc * 100
    elif args.metric == "collision":
        v = j.get("collision_count", 0) / dc * 100
    else:
        v = j.get("success_time_to_goal_s_mean", float("nan"))
    cells[(system, tier, scn, tseed)].append(v)


def agg(system, tier, scn):
    per_train = {}
    for (s, t, c, ts), vals in cells.items():
        if s == system and t == tier and c == scn:
            per_train[ts] = statistics.mean(vals)
    if not per_train:
        return None
    if list(per_train) == ["-"]:  # no training seeds: spread over eval seeds
        vals = cells[(system, tier, scn, "-")]
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0), len(vals), "e"
    v = list(per_train.values())
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v), "t"


systems = sorted({k[0] for k in cells}, key=lambda s: (0 if s.startswith("v8full") else 1 if s.startswith("c2ray") else 2, s))
unit = {"success": "success %", "collision": "collision %", "ttg": "time-to-goal s"}[args.metric]
print(f"root={args.root}  metric={unit}  cell = mean +- sd (n; t = training seeds, e = eval seeds)")
for scn in ("16", "17", "18"):
    print("\n" + "=" * 96 + f"\n  {NAME.get(scn, scn)}\n" + "=" * 96)
    print(f"{'system':<18}" + "".join(f"{t:>26}" for t in TIERS))
    for s in systems:
        row = f"{s:<18}"
        for t in TIERS:
            a = agg(s, t, scn)
            row += f"{'-':>26}" if a is None else f"{a[0]:>11.1f} +- {a[1]:<4.1f} ({a[2]}{a[3]})   "[:26].rjust(26)
        print(row)
