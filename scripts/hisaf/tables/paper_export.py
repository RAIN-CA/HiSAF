"""Final consolidation for the paper (2026-09-08): scan all evaluation roots, write one long CSV + a Markdown
summary with intuitive system names. Pure python (no pandas). Later runs of the same cell supersede earlier ones.
Usage: python3 scripts/hisaf/tables/paper_export.py --out outputs/handback/paper_data_YYYYMMDD"""
import argparse, csv, glob, json, os, re, statistics
from collections import defaultdict

NAME = {"v8full": "HiSAF (ours)", "c2ray": "REASAN (retrained, our pipeline)", "absray": "ABS-style RA filter (retrained, our pipeline)",
        "reasan": "REASAN (as released)", "apf": "APF (privileged)", "vo": "VO (privileged)", "noadapter": "No adapter (passthrough)",
        "v8noroll": "HiSAF w/o rollout (ablation)", "v8norisk": "HiSAF w/o risk pooling (ablation)", "v8godview": "HiSAF god-view BEV (ablation)"}
ROOTS = {"outputs/v8_eval": "original", "outputs/eval_sync": "sync-U[0,2]", "outputs/eval_sync_A": "sync-A"}
ORDER = ["v8full", "c2ray", "absray", "reasan", "apf", "vo", "noadapter", "v8noroll", "v8norisk", "v8godview"]
SPECIAL = ("zerotoken", "oracletoken", "pricing", "equiv", "scan", "tune", "nosync", "_sync")   # flagged -> CSV only


def parse_dir(d):
    c = {"flags": ",".join(f.strip("_") for f in SPECIAL if f in d)}
    for pat, key in ((r"_vx([0-9.]+)", "vx"), (r"_spd([0-9.]+)", "spd"), (r"_eps([0-9.]+)", "eps")):
        m = re.search(pat, d)
        if m:
            c[key] = m.group(1)
    m = re.search(r"_noise([0-9.]+)_drop([0-9.]+)", d)
    if m:
        c["noise"] = f"noise{m.group(1)}_drop{m.group(2)}"
    c["tier"] = next((t for t in ("vfast", "fast", "std") if re.search(rf"(?:^|_){t}(?:_|$)", d)), "std")
    m = re.search(r"_(\d{8}_\d{6})", d); c["stamp"] = m.group(1) if m else "00000000_000000"
    return c


rows = []
for root, proto in ROOTS.items():
    for f in sorted(glob.glob(os.path.join(root, "*", "json", "*_scn*_seed*.json"))):
        d = os.path.basename(os.path.dirname(os.path.dirname(f)))
        m = re.match(r"(.+?)_scn(\d+)_seed(\d+)\.json$", os.path.basename(f))
        if m is None:
            continue
        key, scn, eseed = m.group(1), m.group(2), m.group(3)
        try:
            j = json.load(open(f))
        except Exception:
            continue
        c = parse_dir(d)
        ck = str(j.get("checkpoint", "")); ms = re.search(r"_seed(\d+)", ck); mt = re.search(r"_s(\d+)(?:_|$)", d)
        tseed = ms.group(1) if ms else (mt.group(1) if mt else "")
        dc = max(float(j.get("done_count", 0)), 1.0)
        system = f"{key}@{c['spd']}" if "spd" in c else key
        display = NAME.get(key, key) + (f" @{c['spd']} m/s" if "spd" in c else "")
        hold, delay = int(j.get("action_hold", 1)), int(j.get("action_delay_steps", 0))
        if proto.startswith("sync"):
            cond = c["tier"] + (f"-vx{c['vx']}" if "vx" in c else "")   # never merge speed variants into the tier cell
        elif "vx" in c:
            cond = "vx" + c["vx"]
        elif "noise" in c:
            cond = c["noise"]
        elif hold > 1 or delay > 0:
            cond = f"h{hold}d{delay}"
        else:
            cond = c["tier"] if c["tier"] == "std" else c["tier"] + "-unsync"
        rows.append({"protocol": proto, "root": root, "dir": d, "stamp": c["stamp"], "system": system, "display_name": display, "condition": cond,
                     "tier": c["tier"], "flags": c["flags"], "train_seed": tseed, "eval_seed": eseed, "scenario": scn, "action_hold": hold,
                     "action_delay_steps": delay, "done": int(dc), "success_pct": round(j.get("success_count", 0) / dc * 100, 3),
                     "collision_pct": round(j.get("collision_count", 0) / dc * 100, 3), "oor_pct": round(j.get("out_of_road_count", 0) / dc * 100, 3),
                     "fall_pct": round(j.get("fall_count", 0) / dc * 100, 3), "timeout_pct": round(j.get("timeout_count", 0) / dc * 100, 3),
                     "ttg_s": j.get("success_time_to_goal_s_mean", ""), "ra_intervention_rate": j.get("ra_intervention_rate", ""), "checkpoint": ck})

# dedup: for identical (protocol, system, condition, flags, train_seed, eval_seed, scenario) keep the latest stamp
latest = {}
for r in rows:
    k = (r["protocol"], r["system"], r["condition"], r["flags"], r["train_seed"], r["eval_seed"], r["scenario"])
    if k not in latest or latest[k]["stamp"] < r["stamp"]:
        latest[k] = r
for r in rows:
    k = (r["protocol"], r["system"], r["condition"], r["flags"], r["train_seed"], r["eval_seed"], r["scenario"])
    r["superseded"] = 0 if latest[k] is r else 1

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
use = [r for r in rows if r["superseded"] == 0 and r["flags"] == ""]


def cell(sel, metric="success_pct"):
    per = defaultdict(list)
    for r in sel:
        if r[metric] == "" or r[metric] is None:
            continue
        x = float(r[metric])
        if x == x:
            per[r["train_seed"]].append(x)
    per = {k: v for k, v in per.items() if v}
    if not per:
        return "-", ""
    if list(per) == [""]:
        v = per[""]; return f"{statistics.mean(v):.1f}±{(statistics.stdev(v) if len(v) > 1 else 0):.1f}", f"{len(v)}e"
    v = [statistics.mean(x) for x in per.values()]
    return f"{statistics.mean(v):.1f}±{(statistics.stdev(v) if len(v) > 1 else 0):.1f}", f"{len(v)}t"


def systems_in(sel):
    return sorted({r["system"] for r in sel}, key=lambda s: (ORDER.index(s.split("@")[0]) if s.split("@")[0] in ORDER else 99, s))


md = ["# Paper data summary (auto-generated 2026-09-08)", "",
      "Cell = mean±sd, scn16 / scn17 / scn18, then (n): t = training seeds (each first averaged over eval seeds 42/43/44), e = eval seeds.",
      "Scenarios: scn16 diagonal (in-dist) / scn17 head-on (OOD) / scn18 curved (OOD). Speed tiers: std 0.9–1.9, fast 1.9–2.5, vfast 2.5–3.2 m/s.", ""]


def table(title, sel, conds, metric="success_pct"):
    md.append(f"## {title}"); md.append("| System | " + " | ".join(conds) + " |"); md.append("|---|" + "---|" * len(conds))
    for s in systems_in(sel):
        disp = next(r["display_name"] for r in sel if r["system"] == s); cells = []
        for c in conds:
            parts = [cell([r for r in sel if r["system"] == s and r["condition"] == c and r["scenario"] == scn], metric) for scn in ("16", "17", "18")]
            n = next((p[1] for p in parts if p[1]), "")
            cells.append(" / ".join(p[0] for p in parts) + (f" ({n})" if n else ""))
        md.append(f"| {disp} | " + " | ".join(cells) + " |")
    md.append("")


for proto, title in (("sync-A", "Protocol A — collision-course synchronised (main)"), ("sync-U[0,2]", "Protocol U[0,2] — yield-mixed synchronised (appendix)")):
    sel = [r for r in use if r["protocol"] == proto]
    if sel:
        for metric, lab in (("success_pct", "success %"), ("collision_pct", "collision %"), ("ttg_s", "time-to-goal s")):
            table(f"{title}: {lab}", sel, ["std", "fast", "vfast"], metric)
orig = [r for r in use if r["protocol"] == "original"]
std_conds = ["std", "vx1.6", "vx1.2", "vx0.8"]
sel = [r for r in orig if r["condition"] in std_conds]
table("Original protocol (unsynchronised, 0.9–1.9 m/s): command-speed variants, success %", sel, std_conds)
table("Original protocol: time-to-goal s", sel, std_conds, "ttg_s")
table("Original protocol: collision %", sel, std_conds, "collision_pct")
lat = [r for r in orig if r["system"] in ("v8full", "c2ray") and r["train_seed"] == "42" and (r["condition"] == "std" or re.match(r"h\d+d\d+$", r["condition"]))]
conds = sorted({r["condition"] for r in lat}, key=lambda c: (0, 0) if c == "std" else tuple(int(x) for x in re.match(r"h(\d+)d(\d+)$", c).groups()))
table("Original protocol: latency d / decision period h (20 ms steps; training seed 42; d>=50 is warm-up dominated)", lat, conds)
noise = [r for r in orig if r["condition"].startswith("noise") and r["train_seed"] == "42"]
table("Original protocol: sensor corruption (training seed 42)", noise, sorted({r["condition"] for r in noise}))
uns = [r for r in orig if r["condition"] in ("std", "fast-unsync", "vfast-unsync") and r["system"] in ("v8full", "c2ray", "noadapter")]
table("Original protocol: UNsynchronised obstacle speed (encounter-rate artefact; do not use for claims)", uns, ["std", "fast-unsync", "vfast-unsync"])
# ---- headline: head-on gap HiSAF vs retrained REASAN per tier (protocol A and U[0,2]), Welch t over training seeds ----
import math
def seed_means(sel, system, cond, scn="17"):
    per = defaultdict(list)
    for r in sel:
        if r["system"] == system and r["condition"] == cond and r["scenario"] == scn:
            per[r["train_seed"]].append(float(r["success_pct"]))
    return [statistics.mean(v) for v in per.values()]
for proto in ("sync-A", "sync-U[0,2]"):
    sel = [r for r in use if r["protocol"] == proto]
    if not sel:
        continue
    for other, olab in (("c2ray", "REASAN retrained"), ("v8noroll", "HiSAF w/o rollout")):
        for scn_ in ("17", "16", "18"):
            if not seed_means(sel, other, "std", scn_):
                continue
            md.append(f"## scn{scn_} gap, {proto}: HiSAF minus {olab}, training-seed means, Welch t")
            md.append(f"| tier | HiSAF | {olab} | gap (pp) | t | encounter rate e (1 - NoAdapter) | conditional HiSAF / {olab} |")
            md.append("|---|---|---|---|---|---|---|")
            for t in ("std", "fast", "vfast"):
                a_, b_ = seed_means(sel, "v8full", t, scn_), seed_means(sel, other, t, scn_)
                if len(a_) < 2 or len(b_) < 2:
                    continue
                ma, mb = statistics.mean(a_), statistics.mean(b_); sa, sb = statistics.stdev(a_), statistics.stdev(b_)
                se = math.sqrt(sa * sa / len(a_) + sb * sb / len(b_)); tval = (ma - mb) / se if se > 0 else float("nan")
                na = seed_means(sel, "noadapter", t, scn_); e = 1 - statistics.mean(na) / 100 if na else float("nan")
                ca = (ma - (100 - e * 100)) / e if e == e else float("nan"); cb = (mb - (100 - e * 100)) / e if e == e else float("nan")
                md.append(f"| {t} | {ma:.1f}±{sa:.1f} (n={len(a_)}) | {mb:.1f}±{sb:.1f} (n={len(b_)}) | {ma - mb:+.1f} | {tval:.2f} | {e:.3f} | {ca:.1f} / {cb:.1f} |")
            md.append("")
md += ["## Suggested mapping to paper figures/tables",
       "- Table (cross-system, main): Protocol A, std tier, success + collision + ttg; rows HiSAF / REASAN retrained / ABS-style / REASAN as-released @2.0 & @0.8 / APF / VO / No adapter.",
       "- Figure (speed extrapolation): Protocol A scn17 success vs tier (std/fast/vfast), mean±sd over 5 training seeds, HiSAF vs REASAN retrained (+ ABS-style); NoAdapter shows constant encounter rate.",
       "- Figure (latency/rate): Original protocol latency table, HiSAF vs REASAN retrained; x = effective staleness = 20*(d + h/2) ms; exclude d>=50 (warm-up artefact).",
       "- Figure (speed-safety Pareto): Original protocol std: success vs ttg for HiSAF@{2.0,1.6,1.2}, REASAN as-released @{0.8,1.2,1.6,2.0}, REASAN retrained @{2.0,1.6,1.2}, APF, VO, NoAdapter.",
       "- Table (ablations): Original protocol std + both synchronised protocols: HiSAF w/o rollout = fully reactive BEV policy, 3 training seeds (no head-on effect; +2.3 pp on crossing cells, 11/12 positive); w/o risk / god-view remain single-seed and are NOT used for claims.",
       "- Appendix: Protocol U[0,2] tables; sensor corruption; UNsynchronised speed table only to illustrate the encounter artefact.",
       "- Protocol definitions: see HANDBACK_experiments_20260904.md sections I/J and MODELS_AND_IMPLEMENTATION_20260904.md section 11."]
open(a.out + ".md", "w").write("\n".join(md))
print(f"rows={len(rows)} (superseded {sum(r['superseded'] for r in rows)}, flagged {sum(1 for r in rows if r['flags'])}) -> {a.out}.csv / .md")
