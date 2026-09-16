"""Export the data behind the protocol-T figures (2026-09-15).

Writes into --outdir:
  timing_long.csv      one row per (scenario, bin, system, speed, training seed): success/collision %, ttg, episodes
  timing_mean.csv      one row per (scenario, bin, system, speed): mean/sd/n over training seeds + gaps vs w/o rollout and vs REASAN
  timing_coverage.txt  cells with fewer than --expect seeds (i.e. still filling)
Same sources and per-seed averaging as plot_timing.py."""
import argparse, csv, glob, json, math, os, re, statistics
from collections import defaultdict

SOURCES = [("outputs/final_20260910/15_timing_geo/*/json/*_scn1[78]_*.json",
            r"(v8\w+)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None),
           ("outputs/final_20260910/14_timing_v2/*/json/*_scn16_*.json",
            r"(v8\w+)__v([\d.]+)__(early|conflict|late)__s(\d+)", "16"),
           ("outputs/final_20260910/16_timing_baselines/*/json/*_scn*_seed*.json",
            r"(\w+?)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None)]
BINS = {"early": "0.0-0.7", "conflict": "0.7-1.3", "late": "1.3-2.0"}

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="outputs/final_20260910/SUMMARY_figs")
ap.add_argument("--expect", type=int, default=5)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

rows = []
for pat, rx, fix in SOURCES:
    for f in glob.glob(pat):
        m = re.match(rx, f.split("/")[-3])
        if m is None:
            continue
        g = m.groups()
        scn, v, b, mdl, sd = (g[1], g[2], g[3], g[0], g[4]) if fix is None else (fix, g[1], g[2], g[0], g[3])
        j = json.load(open(f)); dc = max(j.get("done_count", 0), 1)
        rows.append({"scenario": scn, "bin": b, "tau_s": BINS[b], "system": mdl, "speed_mps": float(v),
                     "train_seed": sd, "eval_json": os.path.basename(f), "episodes": int(dc),
                     "success_pct": round(j.get("success_count", 0) / dc * 100, 3),
                     "collision_pct": round(j.get("collision_count", 0) / dc * 100, 3),
                     "ttg_s": j.get("success_time_to_goal_s_mean", "")})
rows.sort(key=lambda r: (r["scenario"], r["bin"], r["system"], r["speed_mps"], r["train_seed"]))
with open(f"{a.outdir}/timing_long.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

per = defaultdict(lambda: defaultdict(list))
for r in rows:
    per[(r["scenario"], r["bin"], r["system"], r["speed_mps"])][r["train_seed"]].append(r)
def stat(cell, key):
    d = per.get(cell)
    if not d: return None
    xs = [statistics.mean(float(x[key]) for x in v if not x[key] == "") for v in d.values() if any(not x[key] == "" for x in v)]
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0, len(xs)) if xs else None
out, short = [], []
for cell in sorted(per, key=lambda c: (c[0], c[1], c[2], c[3])):
    scn, b, mdl, v = cell
    s, c, t = stat(cell, "success_pct"), stat(cell, "collision_pct"), stat(cell, "ttg_s")
    rec = {"scenario": scn, "bin": b, "tau_s": BINS[b], "system": mdl, "speed_mps": v, "n_seeds": s[2],
           "success_mean": round(s[0], 2), "success_sd": round(s[1], 2),
           "collision_mean": round(c[0], 2) if c else "", "collision_sd": round(c[1], 2) if c else "",
           "ttg_mean": round(t[0], 3) if t else ""}
    for ref, tag in (("v8noroll", "vs_noroll"), ("c2ray", "vs_c2ray")):
        o = stat((scn, b, ref, v), "success_pct")
        if mdl == "v8full" and o:
            se = math.sqrt(s[1] ** 2 / s[2] + o[1] ** 2 / o[2])
            rec[f"gap_{tag}_pp"] = round(s[0] - o[0], 2)
            rec[f"welch_t_{tag}"] = round((s[0] - o[0]) / se, 2) if se > 0 else ""
        else:
            rec[f"gap_{tag}_pp"] = ""; rec[f"welch_t_{tag}"] = ""
    out.append(rec)
    if s[2] < a.expect: short.append(f"{scn} {b:8s} {mdl:9s} v{v:<4} n={s[2]}/{a.expect}")
with open(f"{a.outdir}/timing_mean.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
with open(f"{a.outdir}/timing_coverage.txt", "w") as fh:
    fh.write(f"cells with fewer than {a.expect} training seeds (still filling) - {len(short)} of {len(out)}\n")
    fh.write("\n".join(short) + ("\n" if short else "(none)\n"))
print(f"rows={len(rows)} cells={len(out)} incomplete={len(short)} -> {a.outdir}/timing_long.csv, timing_mean.csv, timing_coverage.txt")
