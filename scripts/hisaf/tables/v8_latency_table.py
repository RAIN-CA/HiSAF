"""Latency / rate / combined summary: scans outputs/v8_eval/<KEY>*_matrix_*/json, groups cells by
(action_hold, action_delay_steps) read from each json (latest dir wins per cell). Also shows mean
time-to-goal of successful episodes when the json carries it (eval.py patch #2).
Usage: python3 /tmp/hisaf_v8/v8_latency_table.py        MODEL_KEY=v8full (default) | v8noroll ..."""
import glob, json, os, statistics
from collections import defaultdict

KEY = os.environ.get("MODEL_KEY", "v8full")
SEEDS = os.environ.get("SEEDS", "42 43 44").split()
SCNS = os.environ.get("SCENARIOS", "16 17 18").split()
NAME = {"16": "scn16 diagonal (in-dist)", "17": "scn17 head-on (OOD)", "18": "scn18 curved (OOD)"}
cells = {}  # (h, d, scn, seed) -> (dirname, dict)
for f in sorted(glob.glob(f"outputs/v8_eval/{KEY}*_matrix_*/json/{KEY}_scn*_seed*.json")):
    try:
        j = json.load(open(f))
    except Exception:
        continue
    if not str(j.get("eval_policy", "model")) == "model":
        continue
    scn, seed = str(j.get("scenario", "")), str(j.get("seed", ""))
    if not os.path.basename(f) == f"{KEY}_scn{scn}_seed{seed}.json":  # name/json disagreement -> skip
        continue
    d = os.path.basename(os.path.dirname(os.path.dirname(f)))
    if "vx" in d or "tag" in d:  # speed-variant runs are not latency cells
        continue
    k = (int(j.get("action_hold", 1)), int(j.get("action_delay_steps", 0)), scn, seed)
    if k not in cells or cells[k][0] < d:
        cells[k] = (d, j)
combos = sorted({(k[0], k[1]) for k in cells})
print(f"model={KEY}  seeds={','.join(SEEDS)}  period=20*hold ms, latency=20*delay ms; ttg = mean time-to-goal of successes (s)")
for scn in SCNS:
    print("\n" + "=" * 104 + f"\n  {NAME.get(scn, scn)}\n" + "=" * 104)
    print(f"{'hold':>5} {'delay':>6} {'period':>7} {'lat.':>6} {'succ%':>13} {'coll%':>13} {'tmo%':>6} {'ttg_s':>6} {'episodes':>9} {'seeds':>6}  dir")
    for h, dd in combos:
        rows = [cells[(h, dd, scn, s)] for s in SEEDS if (h, dd, scn, s) in cells]
        if not rows:
            continue
        su, co, tm, tt, done = [], [], [], [], 0.0
        for _, j in rows:
            dc = max(float(j.get("done_count", 0)), 1.0)
            su.append(j.get("success_count", 0) / dc * 100); co.append(j.get("collision_count", 0) / dc * 100)
            tm.append(j.get("timeout_count", 0) / dc * 100); done += dc
            if "success_time_to_goal_s_mean" in j:
                tt.append(float(j["success_time_to_goal_s_mean"]))
        sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
        ttg = f"{statistics.mean(tt):6.2f}" if tt else "   n/a"
        print(f"{h:>5} {dd:>6} {20*h:>5}ms {20*dd:>4}ms {statistics.mean(su):>6.1f}+-{sd(su):<4.1f} {statistics.mean(co):>6.1f}+-{sd(co):<4.1f}"
              f" {statistics.mean(tm):>6.1f} {ttg} {int(done):>9d} {len(rows):>6d}  {rows[0][0]}")
