"""Protocol-T figures (2026-09-15) - single entry point, replaces plot_timing_curves.py / plot_timing_grid.py.

Reads the evaluation json of the time-jittered co-arrival campaign:
  outputs/final_20260910/14_timing_v2/<model>__v<V>__<bin>__s<SEED>/json/*_scn16_*.json      (LOOP, LOOP w/o rollout; scn16)
  outputs/final_20260910/15_timing_geo/<model>__scn<S>__v<V>__<bin>__s<SEED>/json/...        (LOOP, LOOP w/o rollout; scn17/18)
  outputs/final_20260910/16_timing_baselines/<model>__scn<S>__v<V>__<bin>__s<SEED>/json/...  (REASAN retrained, ABS-style)

Figures
  --figs grid   3x3 panel: rows = scenario (16/17/18), cols = tau bin (where the crossing
                falls inside the 1 s forecast horizon), one line per system, mean over training seeds.
  --figs bins   one figure per bin (3 stacked scenario panels), optional per-seed traces.
  --figs both   (default)

Usage
  python3 scripts/hisaf/tables/plot_timing.py                        # grid + bins, success
  python3 scripts/hisaf/tables/plot_timing.py --metric collision
  python3 scripts/hisaf/tables/plot_timing.py --figs bins --seed_traces
  python3 scripts/hisaf/tables/plot_timing.py --no_train_marks       # drop the 0.9/1.9 guides
"""
import argparse, glob, json, os, re, statistics
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Training obstacle-speed support, verified against the archived params/env.yaml of every run
# (dynamic_obstacle_min_speed: 0.9, dynamic_obstacle_max_speed: 1.9).
TRAIN_VMIN, TRAIN_VMAX = 0.9, 1.9

OURS = "LOOP"   # paper-facing name of our system; internal keys stay v8full / v8noroll
SYS = [("v8full", "#1f77b4", "-", "o", f"{OURS} (ours)"),
       ("v8noroll", "#d62728", "--", "s", f"{OURS} w/o rollout"),
       ("c2ray", "#2ca02c", "-.", "^", "REASAN (retrained)"),
       ("absray", "#9467bd", ":", "v", "ABS-style (retrained)")]
COLS = [("early", r"$\tau\approx$0-0.7 s (frames 0-3)"),
        ("conflict", r"$\tau\approx$0.7-1.3 s (horizon edge)"),
        ("late", r"$\tau\approx$1.3-2.0 s (beyond horizon)")]
ROWS = [("16", "diagonal"), ("17", "head-on"), ("18", "curved")]
SOURCES = [("outputs/final_20260910/15_timing_geo/*/json/*_scn1[78]_*.json",
            r"(v8\w+)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None),
           ("outputs/final_20260910/14_timing_v2/*/json/*_scn16_*.json",
            r"(v8\w+)__v([\d.]+)__(early|conflict|late)__s(\d+)", "16"),
           ("outputs/final_20260910/16_timing_baselines/*/json/*_scn*_seed*.json",
            r"(\w+?)__scn(\d+)__v([\d.]+)__(early|conflict|late)__s(\d+)", None)]


def load(metric):
    key = "success_count" if metric == "success" else "collision_count"
    raw = defaultdict(lambda: defaultdict(list))          # (scn, bin, sys, v) -> seed -> [values]
    for pat, rx, fix in SOURCES:
        for f in glob.glob(pat):
            m = re.match(rx, f.split("/")[-3])
            if m is None:
                continue
            g = m.groups()
            scn, v, b, mdl, sd = (g[1], g[2], g[3], g[0], g[4]) if fix is None else (fix, g[1], g[2], g[0], g[3])
            j = json.load(open(f))
            raw[(scn, b, mdl, float(v))][sd].append(j[key] / max(j.get("done_count", 0), 1) * 100)
    return raw


def series(raw, scn, b, mdl):
    """[(v, mean over training seeds)] - each seed first averaged over its evaluation seeds."""
    vs = sorted({k[3] for k in raw if k[0] == scn and k[1] == b and k[2] == mdl})
    out = []
    for v in vs:
        per = raw[(scn, b, mdl, v)]
        out.append((v, statistics.mean(statistics.mean(x) for x in per.values())))
    return out


def seed_series(raw, scn, b, mdl):
    """{seed: [(v, mean)]} for the faint per-seed traces."""
    vs = sorted({k[3] for k in raw if k[0] == scn and k[1] == b and k[2] == mdl})
    per_seed = defaultdict(list)
    for v in vs:
        for sd, xs in raw[(scn, b, mdl, v)].items():
            per_seed[sd].append((v, statistics.mean(xs)))
    return per_seed


def decorate(ax, a):
    if not a.no_train_marks:
        for x in (TRAIN_VMIN, TRAIN_VMAX):
            ax.axvline(x, color="0.55", lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.grid(alpha=0.22, lw=0.5)
    ax.tick_params(labelsize=7)


def fig_grid(raw, a):
    rows_s = [r for r in ROWS if r[0] in a.scenarios.split(",")]
    cols_b = [c for c in COLS if c[0] in a.bins.split(",")]
    outer, inner = (cols_b, rows_s) if a.transpose else (rows_s, cols_b)
    n, nc = len(outer), len(inner)
    ylim = {}
    for scn, _ in rows_s:
        vals = [y for b, _ in cols_b for sy, *_ in SYS for _, y in series(raw, scn, b, sy)]
        if vals:
            lo, hi = min(vals), max(vals); ylim[scn] = (lo, hi, max((hi - lo) * 0.10, 0.5))
    w_ax = 1.95 * nc + 1.3; w_leg = 1.60; w_tot = w_ax + w_leg
    fig, axes = plt.subplots(n, nc, figsize=(w_tot, 1.45 * n + 0.55), sharex=True, squeeze=False)
    for i, okey in enumerate(outer):
        for j, ikey in enumerate(inner):
            (scn, rn), (b, ct) = (ikey, okey) if a.transpose else (okey, ikey)
            if scn not in ylim:
                continue
            lo, hi, pad = ylim[scn]
            ax = axes[i][j]
            for s, col, ls, mk, lab in SYS:
                xy = series(raw, scn, b, s)
                if xy:
                    ax.plot([p[0] for p in xy], [p[1] for p in xy], ls, marker=mk, color=col,
                            ms=2.8, lw=1.4, label=lab if (i == 0 and j == 0) else None)
            ax.set_ylim(lo - pad, hi + pad)
            decorate(ax, a)
            if i == 0:
                ax.set_title(f"scn{scn} {rn}" if a.transpose else ct, fontsize=7.5, pad=3)
            if j == 0:
                ax.set_ylabel(f"{a.metric} %" if a.transpose else f"scn{scn} {rn}\n{a.metric} %", fontsize=7.5)
            if i == n - 1:
                ax.set_xlabel("mover speed (m/s)", fontsize=7.5)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=1, fontsize=7.5, loc="center left", bbox_to_anchor=(w_ax / w_tot, 0.5),
               frameon=False, handlelength=2.2, labelspacing=0.9, borderaxespad=0.0)
    fig.tight_layout(rect=(0, 0, w_ax / w_tot, 1))
    fig.subplots_adjust(hspace=0.16, wspace=0.20)
    tag = ("" if len(rows_s) == 3 else "_scn" + "".join(r[0] for r in rows_s)) + ("" if len(cols_b) == 3 else "_" + "".join(c[0][0] for c in cols_b))
    save(fig, a, f"fig_timing_grid_{a.metric}{tag}")


def fig_bins(raw, a):
    for b, ct in COLS:
        fig, axes = plt.subplots(3, 1, figsize=(4.6, 8.0), sharex=True)
        for ax, (scn, rn) in zip(axes, ROWS):
            for s, col, ls, mk, lab in SYS:
                if a.seed_traces:
                    for _, tr in sorted(seed_series(raw, scn, b, s).items()):
                        ax.plot([p[0] for p in tr], [p[1] for p in tr], color=col, lw=0.7, alpha=0.28)
                xy = series(raw, scn, b, s)
                if xy:
                    ax.plot([p[0] for p in xy], [p[1] for p in xy], ls, marker=mk, color=col,
                            ms=3.5, lw=1.8, label=lab)
            decorate(ax, a)
            ax.set_ylabel(f"{a.metric} %", fontsize=8)
            ax.set_title(f"scn{scn} {rn}", fontsize=9, loc="left")
        axes[0].legend(fontsize=7.5, loc="best")
        axes[-1].set_xlabel("mover speed (m/s)", fontsize=8)
        fig.suptitle(f"Protocol T - crossing at {ct}\nmean over training seeds"
                     + ("; thin lines = individual seeds" if a.seed_traces else ""), fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, a, f"fig_timing_{a.metric}_{b}")


def save(fig, a, stem):
    for ext, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(f"{a.outdir}/{stem}.{ext}", **({"dpi": dpi} if dpi else {}))
    plt.close(fig)
    print(f"-> {a.outdir}/{stem}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="success", choices=["success", "collision"])
    ap.add_argument("--figs", default="both", choices=["grid", "bins", "both"])
    ap.add_argument("--seed_traces", action="store_true", help="per-bin figures: draw faint per-seed lines")
    ap.add_argument("--no_train_marks", action="store_true", help="drop the 0.9/1.9 training-support guides")
    ap.add_argument("--transpose", action="store_true", help="scenarios as columns, tau bins as rows (for single-bin figures)")
    ap.add_argument("--bins", default="early,conflict,late", help="comma-separated subset of tau bins to draw")
    ap.add_argument("--scenarios", default="16,17,18", help="comma-separated subset, e.g. 17 for a single-row figure")
    ap.add_argument("--outdir", default="outputs/final_20260910/SUMMARY_figs")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    raw = load(a.metric)
    cells = len({(k[0], k[1], k[2], k[3]) for k in raw})
    print(f"loaded {cells} (scenario, bin, system, speed) cells for metric={a.metric}")
    if not cells:
        raise SystemExit("[ABORT] no json found - run from the repo root")
    if a.figs in ("grid", "both"):
        fig_grid(raw, a)
    if a.figs in ("bins", "both"):
        fig_bins(raw, a)


if __name__ == "__main__":
    main()
