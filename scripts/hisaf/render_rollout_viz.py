"""Render dumped rollout prediction samples (npz with C[1024], P[5,1024], F[5,1024]).

Each sample -> one PNG: top row = current frame C then true future frames F_k;
bottom row = predicted frames P_k (per-panel min-max normalised, raw logits have
arbitrary scale). Panel titles carry per-frame Pearson r(P_k, F_k)."""

import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-8 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--grid", type=int, default=32)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dump_dir, "sample_*.npz")))
    if not files:
        print(f"no samples under {args.dump_dir}")
        return
    out_dir = os.path.join(args.dump_dir, "rendered")
    os.makedirs(out_dir, exist_ok=True)
    g = args.grid

    def hud(a):
        """Head-up display: obs packs rows=y, cols=x (meshgrid ij + row-major).
        Transpose puts forward (x) on the vertical axis; column flip puts the
        robot's LEFT (+y) on the image LEFT. With origin='lower': fwd=up."""
        return a.reshape(g, g).T[:, ::-1]

    all_r = []
    for f in files:
        d = np.load(f)
        C, P, F = d["C"], d["P"], d["F"]
        stride = int(d["stride"]) if "stride" in d else 5
        K = F.shape[0]
        rs = [_corr(P[k], F[k]) for k in range(K)]
        all_r.append(rs)
        fig, axes = plt.subplots(2, K + 1, figsize=(2.1 * (K + 1), 4.6))
        vmax = max(float(F.max()), float(C.max()), 1e-6)
        axes[0, 0].imshow(hud(C), origin="lower", vmin=0, vmax=vmax)
        axes[0, 0].set_title("C (now, fwd=up)", fontsize=9)
        axes[1, 0].axis("off")
        for k in range(K):
            axes[0, k + 1].imshow(hud(F[k]), origin="lower", vmin=0, vmax=vmax)
            axes[0, k + 1].set_title(f"F t+{stride*(k+1)}", fontsize=9)
            pk = P[k]
            pk = (pk - pk.min()) / max(pk.max() - pk.min(), 1e-8)
            axes[1, k + 1].imshow(hud(pk), origin="lower", vmin=0, vmax=1)
            axes[1, k + 1].set_title(f"P r={rs[k]:.2f}", fontsize=9)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(os.path.basename(f) + f"   mean r={np.nanmean(rs):.3f}   [fwd=up, robot-left=left]", fontsize=10)
        fig.tight_layout()
        png = os.path.join(out_dir, os.path.basename(f).replace(".npz", ".png"))
        fig.savefig(png, dpi=150)
        plt.close(fig)
    arr = np.array(all_r)
    print(f"rendered {len(files)} samples -> {out_dir}")
    print("mean r per k:", np.round(np.nanmean(arr, axis=0), 3).tolist())


if __name__ == "__main__":
    main()
