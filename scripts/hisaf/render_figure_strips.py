"""Compose paper figure strips from FigCam shots.

Each shot_*.npz holds PHOTOS [6,H,W,3/4] (t..t+1.0s, world-fixed top-down),
C [1024], T [5*1024] oracle targets, P [5,1024] prediction, FLOW [5,2,g,g]
metres, ALPHA [5,1024]. Layout: row0 photos, row1 C+T, row2 P, row3 flow
quiver. Usage: python3 render_figure_strips.py SHOT_DIR
"""

import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def hud(a, g=32):
    return a.reshape(g, g).T[:, ::-1]


def main():
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "shot_*.npz")))
    if not files:
        print(f"no shots under {root}")
        return
    out_dir = os.path.join(root, "strips")
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        d = np.load(f)
        has_photo = "PHOTOS" in d.files
        C = d["C"]
        T = d["T"].reshape(5, -1) if "T" in d.files else None
        P = d["P"] if "P" in d.files else None
        FL = d["FLOW"] if "FLOW" in d.files else None
        rows = 1 + (1 if T is not None else 0) + (1 if P is not None else 0) + (1 if FL is not None else 0)
        fig, axes = plt.subplots(rows, 6, figsize=(15, 2.6 * rows))
        if rows == 1:
            axes = axes[None, :]
        r = 0
        for j in range(6):
            ax = axes[r, j]
            if has_photo:
                ax.imshow(d["PHOTOS"][j][..., :3])
            ax.set_title(f"sim t+{j*10}", fontsize=9)
        r += 1
        if T is not None:
            axes[r, 0].imshow(hud(C), origin="lower", vmin=0, vmax=1)
            axes[r, 0].set_title("C (fwd=up)", fontsize=9)
            for k in range(5):
                axes[r, k + 1].imshow(hud(T[k]), origin="lower", vmin=0, vmax=1)
                axes[r, k + 1].set_title(f"oracle T k={k+1}", fontsize=9)
            r += 1
        if P is not None:
            axes[r, 0].axis("off")
            axes[r, 0].text(0.1, 0.5, "V6.1 pred", fontsize=10)
            for k in range(5):
                axes[r, k + 1].imshow(hud(P[k]), origin="lower", vmin=0, vmax=1)
                axes[r, k + 1].set_title(f"P k={k+1}", fontsize=9)
            r += 1
        if FL is not None:
            g = FL.shape[-1]
            ling = np.linspace(-2.0, 2.0, g)
            gyq, gxq = np.meshgrid(ling, ling, indexing="ij")
            axes[r, 0].axis("off")
            axes[r, 0].text(0.1, 0.5, "flow (m)\n(red, on truth)", fontsize=9)
            for k in range(5):
                ax = axes[r, k + 1]
                if T is not None:
                    ax.imshow(hud(T[k]), origin="lower", extent=(-2, 2, -2, 2), vmin=0, vmax=1, cmap="Greys", alpha=0.35)
                ax.quiver(-gyq, gxq, -FL[k, 1], FL[k, 0], color="tab:red", scale=10.0, width=0.009)
                ax.set_xlim(-2.1, 2.1)
                ax.set_ylim(-2.1, 2.1)
                ax.set_aspect("equal")
                ax.set_title(f"flow k={k+1}", fontsize=9)
        for ax in axes.reshape(-1):
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        png = os.path.join(out_dir, os.path.basename(f).replace(".npz", ".png"))
        fig.savefig(png, dpi=110)
        plt.close(fig)
        print("[strip]", png)


if __name__ == "__main__":
    main()
