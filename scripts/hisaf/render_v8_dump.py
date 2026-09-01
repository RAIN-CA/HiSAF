"""Render V8 perception dumps (npz from HisafV8PerceptionMixin) to PNG strips.

Usage: python3 scripts/hisaf/render_v8_dump.py <dump_dir> [--max 10] [--out <dir>]
Columns: sensor C_t (+ raw LiDAR points), analytic C_t, T_1..T_K (oracle, current frame).
Rows: dumped envs. Obstacle outlines (physical radius) are drawn from centres_b.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"matplotlib needed: {exc}")


def render_one(path: str, out_dir: str):
    d = np.load(path)
    G, xmin, xmax, ymin, ymax = [float(v) for v in d["grid"]]
    G = int(G)
    obs = d["bev_obs"]
    ana = d["bev_analytic"]
    orc = d["oracle"]
    n, K = orc.shape[0], orc.shape[1]
    cb = d["centers_b"]
    cv = d["centers_valid"]
    radii = d["radii"]
    pts = d["points_b"] if "points_b" in d else None
    pok = d["points_ok"] if "points_ok" in d else None
    cols = 2 + K
    fig, axes = plt.subplots(n, cols, figsize=(2.2 * cols, 2.2 * n), squeeze=False)
    extent = [xmin - (xmax - xmin) / (G - 1) / 2, xmax + (xmax - xmin) / (G - 1) / 2,
              ymin - (ymax - ymin) / (G - 1) / 2, ymax + (ymax - ymin) / (G - 1) / 2]
    for i in range(n):
        panels = [("sensor C_t", obs[i]), ("analytic C_t", ana[i])] + [(f"T_{k+1}", orc[i, k]) for k in range(K)]
        for j, (title, img) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img, origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=1.0)
            for s in range(cb.shape[1]):
                if cv[i, s]:
                    ax.add_patch(Circle((cb[i, s, 0], cb[i, s, 1]), float(radii[s]), fill=False, ec="cyan", lw=0.6))
            if j == 0 and pts is not None:
                p = pts[i][pok[i]]
                ax.scatter(p[:, 0], p[:, 1], s=1.5, c="lime", alpha=0.7)
            ax.plot([0], [0], marker=">", color="white", ms=5)
            ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"env{i} scn{int(d['scenario'][i])} len{int(d['episode_len'][i])}", fontsize=7)
    fig.suptitle(f"{os.path.basename(path)}  step={int(d['step'])}  (cyan: true obstacle outlines, green: LiDAR points)", fontsize=8)
    fig.tight_layout()
    out = os.path.join(out_dir, os.path.basename(path).replace(".npz", ".png"))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dump_dir, "v8_dump_*.npz")))
    if not files:
        raise SystemExit(f"no v8_dump_*.npz in {a.dump_dir}")
    out_dir = a.out or os.path.join(a.dump_dir, "png")
    os.makedirs(out_dir, exist_ok=True)
    step = max(1, len(files) // max(1, a.max))
    done = []
    for f in files[::step][: a.max]:
        done.append(render_one(f, out_dir))
    print(f"[render_v8_dump] {len(done)} png -> {out_dir}")
    for p in done:
        print("  ", p)


if __name__ == "__main__":
    main()
