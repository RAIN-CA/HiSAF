"""Render V5 ego-decoupled rollout dumps (npz with C, P[K], F[K], pose0, poseF[K]).

For each sample the observed future frames F_k (stored in frame_{t+dk}) are
warped back into the current frame via the recorded poses, so the comparison
row shares the coordinate frame with the predictions P_k. Out-of-window cells
are masked (gray). Panel titles carry the masked Pearson r(P_k, Fw_k); a
summary of mean r per horizon is printed. Falls back to raw F when poses are
absent (legacy dumps).
Usage: python3 render_rollout_viz_v5.py DUMP_DIR [--grid 32]
"""

import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

XMIN = float(os.environ.get("HISAF_BEV_XMIN", "-2.0"))
XMAX = float(os.environ.get("HISAF_BEV_XMAX", "2.0"))
YMIN = float(os.environ.get("HISAF_BEV_YMIN", "-2.0"))
YMAX = float(os.environ.get("HISAF_BEV_YMAX", "2.0"))


def warp_to_current(f_flat, pose_t, pose_u, g):
    """Bilinear-sample future frame (frame_u) at current-frame cell centers."""
    img = f_flat.reshape(g, g)
    xs = np.linspace(XMIN, XMAX, g)
    ys = np.linspace(YMIN, YMAX, g)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    px = xx.reshape(-1)
    py = yy.reshape(-1)
    a = pose_t[2] - pose_u[2]
    ca, sa = np.cos(a), np.sin(a)
    cu, su = np.cos(pose_u[2]), np.sin(pose_u[2])
    dx = pose_t[0] - pose_u[0]
    dy = pose_t[1] - pose_u[1]
    tx = cu * dx + su * dy
    ty = -su * dx + cu * dy
    qx = ca * px - sa * py + tx
    qy = sa * px + ca * py + ty
    gx = (qx - XMIN) / max(XMAX - XMIN, 1e-6) * (g - 1)
    gy = (qy - YMIN) / max(YMAX - YMIN, 1e-6) * (g - 1)
    mask = (gx >= 0) & (gx <= g - 1) & (gy >= 0) & (gy <= g - 1)
    gx = np.clip(gx, 0, g - 1)
    gy = np.clip(gy, 0, g - 1)
    x0 = np.floor(gx).astype(int)
    y0 = np.floor(gy).astype(int)
    x1 = np.minimum(x0 + 1, g - 1)
    y1 = np.minimum(y0 + 1, g - 1)
    wx = gx - x0
    wy = gy - y0
    v = (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy)
         + img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy)
    v = v * mask
    return v, mask.astype(np.float64)


def masked_corr(a, b, w):
    ws = max(w.sum(), 1.0)
    am = (a - (a * w).sum() / ws) * w
    bm = (b - (b * w).sum() / ws) * w
    d = np.sqrt((am * am).sum() * (bm * bm).sum())
    return float((am * bm).sum() / d) if d > 1e-8 else float("nan")


def hud(a, g):
    """Head-up display: rows=y, cols=x -> forward(x)=up, robot-left(+y)=left."""
    return a.reshape(g, g).T[:, ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--sigmoid", action="store_true", help="display/compare sigmoid(P) on fixed 0..1 scale (V6 dumps)")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dump_dir, "sample_*.npz")))
    if not files:
        print(f"no samples under {args.dump_dir}")
        return
    out_dir = os.path.join(args.dump_dir, "rendered_v5")
    os.makedirs(out_dir, exist_ok=True)
    g = args.grid
    all_r = []
    all_rcf = []
    for f in files:
        d = np.load(f)
        C, P, F = d["C"], d["P"], d["F"]
        if args.sigmoid:
            P = 1.0 / (1.0 + np.exp(-P))
        stride = int(d["stride"]) if "stride" in d.files else 5
        K = F.shape[0]
        has_tail = "T" in d.files
        has_pose = ("pose0" in d.files) and ("poseF" in d.files)
        Fw = np.zeros_like(F)
        M = np.ones_like(F)
        if has_tail:
            Fw = d["T"]
        elif has_pose:
            for k in range(K):
                Fw[k], M[k] = warp_to_current(F[k], d["pose0"], d["poseF"][k], g)
        else:
            Fw = F
        rs = [masked_corr(P[k], Fw[k], M[k]) for k in range(K)]
        rcf = [masked_corr(C, Fw[k], M[k]) for k in range(K)]
        all_r.append(rs)
        all_rcf.append(rcf)
        tagm = "oracle-T" if has_tail else ("ego-decoupled" if has_pose else "RAW(legacy)")
        fig, axes = plt.subplots(2, K + 1, figsize=(2.1 * (K + 1), 4.8))
        vmax = max(float(Fw.max()), float(C.max()), 1e-6)
        axes[0, 0].imshow(hud(C, g), origin="lower", vmin=0, vmax=vmax)
        axes[0, 0].set_title("C (now, fwd=up)", fontsize=9)
        axes[1, 0].axis("off")
        axes[1, 0].text(0.05, 0.5, tagm, fontsize=9)
        for k in range(K):
            fw = hud(Fw[k], g).copy()
            mk = hud(M[k], g) < 0.5
            fw_m = np.ma.masked_array(fw, mask=mk)
            cmap = plt.cm.viridis.copy()
            cmap.set_bad(color="0.55")
            axes[0, k + 1].imshow(fw_m, origin="lower", vmin=0, vmax=vmax, cmap=cmap)
            axes[0, k + 1].set_title(f"Fw t+{stride*(k+1)}", fontsize=9)
            pk = P[k]
            if not args.sigmoid:
                pk = (pk - pk.min()) / max(pk.max() - pk.min(), 1e-8)
            axes[1, k + 1].imshow(hud(pk, g), origin="lower", vmin=0, vmax=1)
            axes[1, k + 1].set_title(f"P r={rs[k]:.2f}", fontsize=9)
        for ax in axes.reshape(-1):
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        png = os.path.join(out_dir, os.path.basename(f).replace(".npz", ".png"))
        fig.savefig(png, dpi=110)
        plt.close(fig)
    A = np.array(all_r, dtype=np.float64)
    B = np.array(all_rcf, dtype=np.float64)
    print(f"rendered {len(files)} samples -> {out_dir}")
    print("k  mean r(P,Fw)  mean r(C,Fw)[persistence]")
    for k in range(A.shape[1]):
        print(f"{k+1}  {np.nanmean(A[:, k]):>10.4f}  {np.nanmean(B[:, k]):>10.4f}")


if __name__ == "__main__":
    main()
