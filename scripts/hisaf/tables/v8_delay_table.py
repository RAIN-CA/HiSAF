"""Delay-sweep summary (command-line only). d=0 row = the plain matrix dir (same code path, verified bit-equal).
Usage: python3 /tmp/hisaf_v8/v8_delay_table.py            (MODEL_KEY=v8full default; MODEL_KEY=v8noroll for the contrast)
Dirs:  d=0 -> outputs/v8_eval/<key>_matrix_*  (latest)     d>0 -> outputs/v8_eval/<key>_delay<d>_matrix_*  (latest)"""
import glob, json, os, statistics

KEY = os.environ.get("MODEL_KEY", "v8full")
DELAYS = [int(x) for x in os.environ.get("DELAYS", "0 1 2 5 10 25").split()]
SEEDS = os.environ.get("SEEDS", "42 43 44").split()
SCNS = os.environ.get("SCENARIOS", "16 17 18").split()
NAME = {"16": "scn16 diagonal (in-dist)", "17": "scn17 head-on (OOD)", "18": "scn18 curved (OOD)"}


def latest(pat):
    ds = sorted(glob.glob(pat))
    return ds[-1] if ds else ""


def cell(root, scn, seed):
    try:
        d = json.load(open(os.path.join(root, "json", f"{KEY}_scn{scn}_seed{seed}.json")))
    except Exception:
        return None
    dc = max(float(d.get("done_count", 0)), 1.0)
    r = {k: d.get(k + "_count", 0) / dc * 100 for k in ("success", "collision", "out_of_road", "timeout")}
    r["done"] = dc
    r["ms"] = float(d.get("action_delay_ms", 0.0))
    return r


def agg(root, scn):
    cs = [c for c in (cell(root, scn, s) for s in SEEDS) if c]
    if not cs:
        return None
    o = {"n": len(cs), "done": sum(c["done"] for c in cs), "ms": cs[0]["ms"]}
    for k in ("success", "collision", "out_of_road", "timeout"):
        v = [c[k] for c in cs]
        o[k] = statistics.mean(v)
        o[k + "_sd"] = statistics.stdev(v) if len(v) > 1 else 0.0
    return o


dirs = {}
for d in DELAYS:
    dirs[d] = latest(f"outputs/v8_eval/{KEY}_matrix_*") if d == 0 else latest(f"outputs/v8_eval/{KEY}_delay{d}_matrix_*")
print(f"model={KEY}  seeds={','.join(SEEDS)}  (success% primary; mean+-sd over eval seeds)")
for d in DELAYS:
    print(f"  d={d:<3d} -> {dirs[d] or '(missing)'}")
for scn in SCNS:
    print("\n" + "=" * 96 + f"\n  {NAME.get(scn, scn)}\n" + "=" * 96)
    print(f"{'delay':>6} {'ms':>6} {'succ%':>13} {'coll%':>13} {'OOR%':>7} {'tmo%':>7} {'episodes':>9} {'seeds':>6}")
    for d in DELAYS:
        a = agg(dirs[d], scn) if dirs[d] else None
        if a is None:
            print(f"{d:>6} {'-':>6} {'(no data)':>13}")
            continue
        print(f"{d:>6} {a['ms']:>6.0f} {a['success']:>6.1f}+-{a['success_sd']:<4.1f} {a['collision']:>6.1f}+-{a['collision_sd']:<4.1f}"
              f" {a['out_of_road']:>6.1f} {a['timeout']:>6.1f} {int(a['done']):>9d} {a['n']:>6d}")
