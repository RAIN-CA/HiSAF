"""Protocol-T speed curves: mean lines + faint per-seed traces (2026-09-14).
Reads 14_timing_v2 (scn16) and 15_timing_geo (scn17/18) json; one figure per bin,
three stacked panels (scn16/17/18). --metric success|collision. Pure matplotlib, PDF+PNG."""
import argparse, glob, json, re
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--metric", default="success", choices=["success", "collision"])
ap.add_argument("--outdir", default="outputs/final_20260910/SUMMARY_figs")
ap.add_argument("--mean_only", action="store_true", help="draw only the 5-seed mean lines (no per-seed traces)")
a = ap.parse_args()
import os; os.makedirs(a.outdir, exist_ok=True)
KEY = "success_count" if a.metric == "success" else "collision_count"
cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # (scn,bin) -> model -> seed -> [(v, val)]
for pat, rx, fix in (("outputs/final_20260910/15_timing_geo/*/json/*_scn1[78]_*.json", r"(v8\w+)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None),
                     ("outputs/final_20260910/14_timing_v2/*/json/*_scn16_*.json", r"(v8\w+)__v([\d.]+)__(early|conflict|late)__s(\d+)", "16"),
                     ("outputs/final_20260910/16_timing_baselines/*/json/*_scn*_seed*.json", r"(\w+?)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None)):
    for f in glob.glob(pat):
        m = re.match(rx, f.split("/")[-3])
        if m is None: continue
        g = m.groups(); scn, v, b, mdl, sd = (g[1], g[2], g[3], g[0], g[4]) if fix is None else (fix, g[1], g[2], g[0], g[3])
        j = json.load(open(f)); cells[(scn, b)][mdl][sd].append((float(v), j[KEY] / max(j.get("done_count", 0), 1) * 100))
SN = {"16": "scn16 diagonal", "17": "scn17 head-on", "18": "scn18 curved"}
CFG = {"v8full": ("#1f77b4", "-", "o", "HiSAF (full)"), "v8noroll": ("#d62728", "--", "s", "w/o rollout"),
       "c2ray": ("#2ca02c", "-.", "^", "REASAN (retrained)"), "absray": ("#9467bd", ":", "v", "ABS-style (retrained)")}
QUAL = {("17", "early"): [0.8], ("16", "early"): [1.0]}
for b in ("early", "conflict", "late"):
    fig, axes = plt.subplots(3, 1, figsize=(4.6, 8.2), sharex=True)
    for ax, scn in zip(axes, ("16", "17", "18")):
        for mdl, (col, ls, mk, lab) in CFG.items():
            per = cells[(scn, b)].get(mdl, {})
            if not per: continue
            allv = sorted({v for tr in per.values() for v, _ in tr})
            for sd, tr in (() if a.mean_only else sorted(per.items())):
                d = defaultdict(list)
                for v, x in tr: d[v].append(x)
                vs = sorted(d); ax.plot(vs, [sum(d[v]) / len(d[v]) for v in vs], color=col, lw=0.7, alpha=0.28)
            mean = []
            for v in allv:
                xs = [sum(x for vv, x in tr if vv == v) / max(sum(1 for vv, _ in tr if vv == v), 1) for tr in per.values() if any(vv == v for vv, _ in tr)]
                mean.append(sum(xs) / len(xs))
            ax.plot(allv, mean, ls, marker=mk, color=col, ms=3.5, lw=2.0, label=lab)
        for q in QUAL.get((scn, b), []) if a.metric == "success" else []:
            ax.axvspan(q - 0.06, q + 0.06, color="#888888", alpha=0.25)
        ax.axvline(1.2, color="k", lw=0.7, ls=":", alpha=0.6)
        ax.set_ylabel(f"{a.metric} %"); ax.set_title(SN[scn], fontsize=9, loc="left"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="best"); axes[-1].set_xlabel("mover speed (m/s)")
    TAU = {"early": "crossing at tau~0-0.7 s ahead (rollout frames 0-3)",
           "conflict": "crossing at tau~0.7-1.3 s ahead (frames 3-5, horizon edge)",
           "late": "crossing at tau~1.3-2.0 s ahead (beyond the 1 s horizon at decision time)"}[b]
    TAU = {"early": "crossing at tau ~0-0.7 s ahead (rollout frames 0-3)",
           "conflict": "crossing at tau ~0.7-1.3 s ahead (frames 3-5, horizon edge)",
           "late": "crossing at tau ~1.3-2.0 s ahead (beyond the 1 s horizon at decision time)"}[b]
    TAU = {"early": "crossing at tau ~0-0.7 s ahead (rollout frames 0-3)",
           "conflict": "crossing at tau ~0.7-1.3 s ahead (frames 3-5, horizon edge)",
           "late": "crossing at tau ~1.3-2.0 s ahead (beyond the 1 s horizon at decision time)"}[b]
    fig.suptitle("Protocol T - " + TAU + "\nmean over 5 training seeds" + ("" if getattr(a, "mean_only", False) else "; thin lines = individual seeds"), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(f"{a.outdir}/fig_timing_{a.metric}_{b}{'_mean' if a.mean_only else ''}.{ext}", **({"dpi": dpi} if dpi else {}))
print(f"figures -> {a.outdir}/fig_timing_{a.metric}_{{early,conflict,late}}.pdf/.png")
