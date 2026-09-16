"""Protocol-T combined grid: rows = scenarios, cols = tau bins, 4 systems, 5-seed means.
Usage: python3 plot_timing_grid.py [--metric success|collision] [--outdir DIR]"""
import argparse, glob, json, re
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--metric", default="success", choices=["success", "collision"])
ap.add_argument("--outdir", default="outputs/final_20260910/SUMMARY_figs"); a = ap.parse_args()
import os; os.makedirs(a.outdir, exist_ok=True)
KEY = "success_count" if a.metric == "success" else "collision_count"
raw = defaultdict(lambda: defaultdict(list))   # (scn, bin, sys, v) -> per-seed values
for pat, rx, fix in (("outputs/final_20260910/15_timing_geo/*/json/*_scn1[78]_*.json", r"(v8\w+)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None),
                     ("outputs/final_20260910/14_timing_v2/*/json/*_scn16_*.json", r"(v8\w+)__v([\d.]+)__(early|conflict|late)__s(\d+)", "16"),
                     ("outputs/final_20260910/16_timing_baselines/*/json/*_scn*_seed*.json", r"(\w+?)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None)):
    for f in glob.glob(pat):
        m = re.match(rx, f.split("/")[-3])
        if m is None: continue
        g = m.groups(); scn, v, b, mdl, sd = (g[1], g[2], g[3], g[0], g[4]) if fix is None else (fix, g[1], g[2], g[0], g[3])
        j = json.load(open(f)); raw[(scn, b, mdl, float(v))][sd].append(j[KEY] / max(j.get("done_count", 0), 1) * 100)
def mean_at(scn, b, mdl, v):
    per = raw.get((scn, b, mdl, v))
    if not per: return None
    xs = [sum(x) / len(x) for x in per.values()]
    return sum(xs) / len(xs)
CFG = [("v8full", "#1f77b4", "-", "o", "HiSAF (ours)"), ("v8noroll", "#d62728", "--", "s", "w/o rollout"),
       ("c2ray", "#2ca02c", "-.", "^", "REASAN (retrained)"), ("absray", "#9467bd", ":", "v", "ABS-style (retrained)")]
COLS = [("early", r"$\tau\approx$0-0.7 s (frames 0-3)"), ("conflict", r"$\tau\approx$0.7-1.3 s (horizon edge)"), ("late", r"$\tau\approx$1.3-2.0 s (beyond horizon)")]
ROWS = [("16", "diagonal"), ("17", "head-on"), ("18", "curved")]
fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.0), sharex=True)
for i, (scn, rn) in enumerate(ROWS):
    vals = [mean_at(scn, b, s, v) for b, _ in COLS for s, *_ in CFG for v in sorted({k[3] for k in raw if k[0] == scn})]
    vals = [x for x in vals if x is not None] or [0, 1]
    lo, hi = min(vals), max(vals); pad = max((hi - lo) * 0.10, 0.5)
    for j, (b, ct) in enumerate(COLS):
        ax = axes[i][j]
        ax.axvspan(0.60, 0.9, color="#c44e52", alpha=0.10, lw=0, zorder=0)   # below training speed floor
        ax.axvspan(1.9, 2.20, color="#4c72b0", alpha=0.10, lw=0, zorder=0)   # above training speed ceiling
        ax.set_xlim(0.72, 2.08)
        if i == 0 and j == 0:
            ax.text(0.81, 0.965, "slow\nOOD", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color="#8c3b3f")
            ax.text(1.97, 0.965, "fast\nOOD", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color="#31507e")
        for s, col, ls, mk, lab in CFG:
            vs = sorted({k[3] for k in raw if k[0] == scn and k[1] == b and k[2] == s})
            xy = [(v, mean_at(scn, b, s, v)) for v in vs]
            xy = [p for p in xy if p[1] is not None]
            if xy: ax.plot([p[0] for p in xy], [p[1] for p in xy], ls, marker=mk, color=col, ms=2.8, lw=1.4, label=lab if (i == 0 and j == 0) else None)
        ax.set_ylim(lo - pad, hi + pad); ax.grid(alpha=0.22, lw=0.5); ax.tick_params(labelsize=7)
        if i == 0: ax.set_title(ct, fontsize=7.5, pad=3)
        if j == 0: ax.set_ylabel(f"scn{scn} {rn}\n{a.metric} %", fontsize=7.5)
        if i == 2: ax.set_xlabel("mover speed (m/s)", fontsize=7.5)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.005), frameon=False, handlelength=2.4, columnspacing=1.4)
fig.text(0.985, 0.5, "tinted = mover speed outside training range (0.9-1.9 m/s)", rotation=90, va="center", ha="right", fontsize=6, color="0.4")
fig.tight_layout(rect=(0, 0, 0.985, 0.945)); fig.subplots_adjust(hspace=0.16, wspace=0.20)
for ext, dpi in (("pdf", None), ("png", 300)):
    fig.savefig(f"{a.outdir}/fig_timing_grid_{a.metric}.{ext}", **({"dpi": dpi} if dpi else {}))
print(f"-> {a.outdir}/fig_timing_grid_{a.metric}.pdf/.png")
