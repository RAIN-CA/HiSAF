"""Cross-system table (command-line text). Rows are label=dir:key pairs; default picks the latest dir per key.
Usage: python3 /tmp/hisaf_v8/v8_baseline_table.py [label=dir:key ...]
  e.g. python3 v8_baseline_table.py "REASAN@0.8=outputs/v8_eval/reasan_fixed_spd0.8_matrix_X:reasan" "REASAN@2.0=...:reasan"
Columns: success / collision / out-of-road / fall / timeout (% of episodes, mean+-sd over seeds) + time-to-goal (s)."""
import glob, json, os, statistics, sys

SEEDS = os.environ.get("SEEDS", "42 43 44").split()
SCNS = os.environ.get("SCENARIOS", "16 17 18").split()
NAME = {"16": "scn16 diagonal (in-dist)", "17": "scn17 head-on (OOD)", "18": "scn18 curved (OOD)"}


def latest(pat):
    ds = sorted(glob.glob(pat))
    return ds[-1] if ds else ""


rows = []
for a in sys.argv[1:]:
    label, rest = a.split("=", 1)
    d, key = rest.rsplit(":", 1)
    rows.append((label, d, key))
if not rows:
    for label, key, pat in (("HiSAF v8full", "v8full", "v8full_matrix_*"), ("NoAdapter", "noadapter", "noadapter_matrix_*"),
                            ("APF (priv.)", "apf", "apf_matrix_*"), ("VO (priv.)", "vo", "vo_matrix_*"),
                            ("REASAN", "reasan", "reasan_fixed*_matrix_*")):
        rows.append((label, latest("outputs/v8_eval/" + pat), key))
for scn in SCNS:
    print("\n" + "=" * 110 + f"\n  {NAME.get(scn, scn)}  [seeds={','.join(SEEDS)}]\n" + "=" * 110)
    print(f"{'system':<22} {'succ%':>13} {'coll%':>13} {'OOR%':>6} {'fall%':>6} {'tmo%':>6} {'ttg_s':>7} {'episodes':>9}  dir")
    for label, d, key in rows:
        su, co, oo, fa, tm, tt, done = [], [], [], [], [], [], 0.0
        for s in SEEDS:
            f = os.path.join(d, "json", f"{key}_scn{scn}_seed{s}.json")
            try:
                j = json.load(open(f))
            except Exception:
                continue
            dc = max(float(j.get("done_count", 0)), 1.0); done += dc
            su.append(j.get("success_count", 0) / dc * 100); co.append(j.get("collision_count", 0) / dc * 100)
            oo.append(j.get("out_of_road_count", 0) / dc * 100); fa.append(j.get("fall_count", 0) / dc * 100)
            tm.append(j.get("timeout_count", 0) / dc * 100)
            if "success_time_to_goal_s_mean" in j:
                tt.append(float(j["success_time_to_goal_s_mean"]))
        if not su:
            print(f"{label:<22} (no data: {d})"); continue
        sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
        ttg = f"{statistics.mean(tt):7.2f}" if tt else "    n/a"
        print(f"{label:<22} {statistics.mean(su):>6.1f}+-{sd(su):<4.1f} {statistics.mean(co):>6.1f}+-{sd(co):<4.1f} {statistics.mean(oo):>6.1f}"
              f" {statistics.mean(fa):>6.1f} {statistics.mean(tm):>6.1f} {ttg} {int(done):>9d}  {os.path.basename(d)}")
