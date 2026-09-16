"""Per-category summaries for the final campaign (outputs/final_20260910), 2026-09-11.
Layout: <ROOT>/<category>/<model>__<tier>[__<cond>...][__sNN]/{SETTING.txt,json/<key>_scn<S>_seed<E>.json}
Writes <ROOT>/SUMMARY/<category>.md (one table set per category, no cross-category blending), ALL_TABLES.md, final_cells.csv.
Usage: python3 final_summary.py [--root outputs/final_20260910]"""
import argparse, csv, glob, json, math, os, re, statistics
from collections import defaultdict

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="outputs/final_20260910")
ap.add_argument("--seeds", default="", help="comma-separated training seeds to keep (e.g. 42,43,44); rows without a training seed are kept")
ap.add_argument("--outdir", default="SUMMARY"); a = ap.parse_args(); KEEP = set(x.strip() for x in a.seeds.split(",") if x.strip())
NAME = {"v8full": "HiSAF (ours)", "v8noroll": "HiSAF w/o rollout (reactive BEV)", "v8norisk": "HiSAF w/o risk pooling", "v8godview": "HiSAF god-view BEV",
        "c2ray": "REASAN (retrained, our pipeline)", "absray": "ABS-style RA filter (retrained)", "reasan": "REASAN (as released)",
        "apf": "APF (privileged)", "vo": "VO (privileged)", "noadapter": "No adapter (passthrough)"}
ORDER = list(NAME); TIERS = ["std", "fast", "vfast"]; SCN = ("16", "17", "18")
rows = []
for f in sorted(glob.glob(os.path.join(a.root, "0*", "*", "json", "*_scn*_seed*.json"))):
    d = os.path.basename(os.path.dirname(os.path.dirname(f))); cat = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))
    m = re.match(r"(.+?)_scn(\d+)_seed(\d+)\.json$", os.path.basename(f))
    if m is None: continue
    key, scn, eseed = m.groups(); toks = d.split("__"); model, tier = toks[0], toks[1]
    conds = [t for t in toks[2:] if not re.match(r"s\d+$", t)]; ms = [t for t in toks[2:] if re.match(r"s\d+$", t)]
    try: j = json.load(open(f))
    except Exception: continue
    ck = str(j.get("checkpoint", "")); mck = re.search(r"_seed(\d+)", ck)
    tseed = ms[0][1:] if ms else (mck.group(1) if mck else "")
    sp = next((c[3:] for c in conds if c.startswith("spd")), "")
    cond = "__".join(c for c in conds if not c.startswith("spd")) or "base"
    setting = open(os.path.join(os.path.dirname(os.path.dirname(f)), "SETTING.txt")).read().strip() if os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(f)), "SETTING.txt")) else ""
    dc = max(float(j.get("done_count", 0)), 1.0)
    rows.append({"category": cat, "dir": d, "model": model, "system": f"{key}@{sp}" if sp else key, "tier": tier, "cond": cond, "train_seed": tseed, "eval_seed": eseed,
                 "scenario": scn, "hold": int(j.get("action_hold", 1)), "delay": int(j.get("action_delay_steps", 0)), "done": int(dc),
                 "success_pct": j.get("success_count", 0) / dc * 100, "collision_pct": j.get("collision_count", 0) / dc * 100,
                 "oor_pct": j.get("out_of_road_count", 0) / dc * 100, "fall_pct": j.get("fall_count", 0) / dc * 100, "timeout_pct": j.get("timeout_count", 0) / dc * 100,
                 "ttg_s": j.get("success_time_to_goal_s_mean", float("nan")), "ra_intervention": j.get("ra_intervention_rate", ""), "setting": setting})
if KEEP: rows = [r for r in rows if r["train_seed"] == "" or r["train_seed"] in KEEP]
os.makedirs(os.path.join(a.root, a.outdir), exist_ok=True)
with open(os.path.join(a.root, a.outdir, "final_cells.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def sel(cat=None, system=None, tier=None, cond=None, scn=None, seed=None):
    return [r for r in rows if (cat is None or r["category"] == cat) and (system is None or r["system"] == system) and (tier is None or r["tier"] == tier)
            and (cond is None or r["cond"] == cond) and (scn is None or r["scenario"] == scn) and (seed is None or r["train_seed"] == seed)]


def stat(rs, metric="success_pct"):
    per = defaultdict(list)
    for r in rs:
        x = float(r[metric]) if r[metric] not in ("", None) else float("nan")
        if x == x: per[r["train_seed"]].append(x)
    per = {k: v for k, v in per.items() if v}
    if not per: return None
    if len(per) == 1: v = next(iter(per.values())); return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v), "e"   # one (or no) training seed: spread over eval seeds
    v = [statistics.mean(x) for x in per.values()]; return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v), "t"


def cell(rs, metric="success_pct"):
    s = stat(rs, metric); return "–" if s is None else f"{s[0]:.1f}±{s[1]:.1f}"


def systems_of(rs):
    return sorted({r["system"] for r in rs}, key=lambda s: (ORDER.index(s.split("@")[0]) if s.split("@")[0] in ORDER else 99, s))


def disp(system):
    k, _, sp = system.partition("@"); return NAME.get(k, k) + (f" @{sp} m/s" if sp else "")


def tier_table(rs, metric, cond="base", tiers=TIERS):
    out = [f"| System | " + " | ".join(f"{t} ({'16/17/18'})" for t in tiers) + " | n |", "|---|" + "---|" * (len(tiers) + 1)]
    for s in systems_of(rs):
        cells, n = [], ""
        for t in tiers:
            parts = [stat(sel(system=s, tier=t, cond=cond, scn=c) if rs is rows else [r for r in rs if r["system"] == s and r["tier"] == t and r["cond"] == cond and r["scenario"] == c], metric) for c in SCN]
            cells.append(" / ".join(f"{p[0]:.1f}±{p[1]:.1f}" if p else "–" for p in parts)); n = n or next((f"{p[2]}{p[3]}" for p in parts if p), "")
        out.append(f"| {disp(s)} | " + " | ".join(cells) + f" | {n} |")
    return "\n".join(out)


def seedmeans(rs, system, tier, scn, cond="base"):
    per = defaultdict(list)
    for r in rs:
        if r["system"] == system and r["tier"] == tier and r["scenario"] == scn and r["cond"] == cond: per[r["train_seed"]].append(float(r["success_pct"]))
    return [statistics.mean(v) for v in per.values()]


def gap_table(rs_a, rs_b, sys_a, sys_b, probe_rs):
    out = [f"| scenario | tier | {disp(sys_a)} | {disp(sys_b)} | gap (pp) | Welch t | e = 1−NoAdapter | conditional a / b |", "|---|---|---|---|---|---|---|---|"]
    for scn, sn in (("17", "head-on"), ("16", "diagonal"), ("18", "curved")):
        for t in TIERS:
            A, B = seedmeans(rs_a, sys_a, t, scn), seedmeans(rs_b, sys_b, t, scn)
            if len(A) < 2 or len(B) < 2: continue
            ma, mb, sa, sb = statistics.mean(A), statistics.mean(B), statistics.stdev(A), statistics.stdev(B)
            se = math.sqrt(sa * sa / len(A) + sb * sb / len(B)); tv = (ma - mb) / se if se > 0 else float("nan")
            na = seedmeans(probe_rs, "noadapter", t, scn); e = 1 - statistics.mean(na) / 100 if na else float("nan")
            ca = (ma - (100 - e * 100)) / e if e == e else float("nan"); cb = (mb - (100 - e * 100)) / e if e == e else float("nan")
            out.append(f"| {sn} | {t} | {ma:.1f}±{sa:.1f} (n={len(A)}) | {mb:.1f}±{sb:.1f} (n={len(B)}) | {ma - mb:+.1f} | {tv:.2f} | {e:.3f} | {ca:.1f} / {cb:.1f} |")
    return "\n".join(out)


HDR = "Protocol: encounter-synchronised U[0,2] (ahead 0–2 m), tiers std 0.9–1.9 / fast 1.9–2.5 / vfast 2.5–3.2 m/s; cells scn16 diagonal / scn17 head-on / scn18 curved, mean±sd; n: t = training seeds (each averaged over eval seeds 42/43/44), e = eval seeds."
docs = {}
c1 = sel("01_main_systems")
docs["01_main_systems"] = "\n\n".join(["# 01 Main systems", HDR, "## Success %", tier_table(c1, "success_pct"), "## Collision %", tier_table(c1, "collision_pct"), "## Time-to-goal (s)", tier_table(c1, "ttg_s"),
    "## HiSAF vs REASAN (retrained): gap, Welch t, encounter-conditional", gap_table(c1, c1, "v8full", "c2ray", c1),
    "## HiSAF vs ABS-style: gap, Welch t", gap_table(c1, c1, "v8full", "absray", c1)])
c2 = sel("02_ablations"); full = sel("01_main_systems", "v8full")
docs["02_ablations"] = "\n\n".join(["# 02 Ablations (HiSAF reference rows taken from 01)", HDR, "## Success %", tier_table(full + c2, "success_pct"), "## Collision %", tier_table(full + c2, "collision_pct"),
    "## HiSAF vs w/o rollout: gap, Welch t, encounter-conditional", gap_table(full, c2, "v8full", "v8noroll", c1),
    "Note: w/o risk pooling and god-view are single training seed (42): descriptive only."])
c3 = sel("03_speed_variants")
sv = ["| System | command vx | success 16/17/18 | ttg 16/17/18 | collision 16/17/18 | n |", "|---|---|---|---|---|---|"]
for s in ("v8full", "c2ray"):
    for cond, lab, src in (("base", "2.0", c1), ("vx1.6", "1.6", c3), ("vx1.2", "1.2", c3)):
        rs = [r for r in src if r["system"] == s and r["tier"] == "std" and r["cond"] == cond]
        if not rs: continue
        p = [stat([r for r in rs if r["scenario"] == c]) for c in SCN]
        sv.append(f"| {disp(s)} | {lab} | " + " / ".join(cell([r for r in rs if r["scenario"] == c]) for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "ttg_s") for c in SCN)
                  + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "collision_pct") for c in SCN) + f" | {p[0][2]}{p[0][3]} |")
for s in ("reasan@2.0", "reasan@1.6", "reasan@1.2", "reasan@0.8"):
    rs = [r for r in c1 if r["system"] == s and r["tier"] == "std"]
    if rs: sv.append(f"| {disp(s)} | {s.split('@')[1]} | " + " / ".join(cell([r for r in rs if r["scenario"] == c]) for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "ttg_s") for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "collision_pct") for c in SCN) + " | 3e |")
docs["03_speed_variants"] = "\n\n".join(["# 03 Command-speed variants (std tier; speed–safety Pareto)", HDR, "\n".join(sv)])
c4 = sel("04_latency"); lt = ["| System | h | d | staleness ms | success 16/17/18 | collision 16/17/18 | ttg 16/17/18 |", "|---|---|---|---|---|---|---|"]
for s in ("v8full", "c2ray"):
    base = [r for r in c1 if r["system"] == s and r["tier"] == "std" and r["train_seed"] == "42"]
    combos = [("base", 1, 0, base)] + sorted({(r["cond"], r["hold"], r["delay"]) for r in c4 if r["system"] == s}, key=lambda x: (x[2] + (x[1] - 1) / 2, x[1]))
    for item in combos:
        cond, h, d = item[0], item[1], item[2]; rs = base if cond == "base" else [r for r in c4 if r["system"] == s and r["cond"] == cond]
        lt.append(f"| {disp(s)} | {h} | {d} | {20 * (d + (h - 1) / 2):.0f} | " + " / ".join(cell([r for r in rs if r["scenario"] == c]) for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "collision_pct") for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "ttg_s") for c in SCN) + " |")
docs["04_latency"] = "\n\n".join(["# 04 Latency d / decision period h (20 ms steps; training seed 42; std tier)", HDR, "\n".join(lt)])
c5 = sel("05_corruption"); ct = ["| System | corruption | success 16/17/18 | collision 16/17/18 |", "|---|---|---|---|"]
for s in ("v8full", "c2ray"):
    base = [r for r in c1 if r["system"] == s and r["tier"] == "std" and r["train_seed"] == "42"]
    ct.append(f"| {disp(s)} | none | " + " / ".join(cell([r for r in base if r["scenario"] == c]) for c in SCN) + " | " + " / ".join(cell([r for r in base if r["scenario"] == c], "collision_pct") for c in SCN) + " |")
    for cond in sorted({r["cond"] for r in c5 if r["system"] == s}):
        rs = [r for r in c5 if r["system"] == s and r["cond"] == cond]
        ct.append(f"| {disp(s)} | {cond} | " + " / ".join(cell([r for r in rs if r["scenario"] == c]) for c in SCN) + " | " + " / ".join(cell([r for r in rs if r["scenario"] == c], "collision_pct") for c in SCN) + " |")
docs["05_corruption"] = "\n\n".join(["# 05 Sensor corruption (training seed 42; std tier)", HDR, "\n".join(ct)])
c6 = sel("06_protocol_checks"); pt = ["| No-adapter probe | protocol | std 16/17/18 | fast 16/17/18 | vfast 16/17/18 |", "|---|---|---|---|---|"]
for cond, lab, src in (("nosync", "unsynchronised (original)", c6), ("protoA", "sync A (collision course, ahead 0)", c6), ("base", "sync U[0,2] (main)", c1)):
    rs = [r for r in src if r["system"] == "noadapter" and r["cond"] == cond]
    if rs: pt.append(f"| success % | {lab} | " + " | ".join(" / ".join(cell([r for r in rs if r["tier"] == t and r["scenario"] == c]) for c in SCN) for t in TIERS) + " |")
docs["06_protocol_checks"] = "\n\n".join(["# 06 Protocol checks (No-adapter success = 1 − encounter rate)", "\n".join(pt),
    "Reading: a flat row means the encounter rate does not depend on obstacle speed (comparisons across tiers are valid); a rising row means faster movers are missed more often."])
allmd = []
for k in sorted(docs):
    open(os.path.join(a.root, a.outdir, k + ".md"), "w").write(docs[k]); allmd.append(docs[k])
open(os.path.join(a.root, a.outdir, "ALL_TABLES.md"), "w").write("\n\n---\n\n".join(allmd))
print(f"cells={len(rows)} seeds={sorted(KEEP) if KEEP else 'all'}  ->  {a.root}/{a.outdir}/{{01..06}}.md, ALL_TABLES.md, final_cells.csv"); print("\n\n---\n\n".join(allmd))
