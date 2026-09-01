"""Offline R[9,K] comparison: recompute command-aligned disc risks from dumps.

Replicates HiSAFModelV6._v6_risk exactly (disc mean, radius 0.45 m, centers at
v_a * 0.2k) on dumped predictions P and oracle targets T, then contrasts two
model dirs on saturation, command spread, oracle rank agreement and the
lateral left-vs-right ordering accuracy that head-on dodging depends on.
Usage: python3 risk_compare.py DIR_A LABEL_A DIR_B LABEL_B
"""

import glob
import os
import sys

import numpy as np
from scipy.stats import spearmanr

G = 32
K = 5
lin = np.linspace(-2.0, 2.0, G)
gy, gx = np.meshgrid(lin, lin, indexing="ij")
cells = np.stack([gx.ravel(), gy.ravel()], -1)
vels = np.array([[0, 0], [2, 0], [2, 0.8], [0, 0.8], [-2, 0.8],
                 [-2, 0], [-2, -0.8], [0, -0.8], [2, -0.8]], dtype=np.float64)
RAD = 0.45
masks = np.zeros((9, K, G * G))
counts = np.zeros((9, K))
for d in range(9):
    for k in range(K):
        c = vels[d] * 0.2 * (k + 1)
        m = (np.linalg.norm(cells - c, axis=-1) <= RAD).astype(np.float64)
        masks[d, k] = m
        counts[d, k] = max(m.sum(), 1.0)

def risk(P):
    return np.einsum("kc,dkc->dk", P, masks) / counts

def analyze(root, label):
    fs = sorted(glob.glob(os.path.join(root, "**", "sample_*.npz"), recursive=True))
    sat_hi = []; sat_lo = []; spread = []; rho = {k: [] for k in range(K)}
    lat_ok = 0; lat_n = 0; err = []
    for f in fs:
        d = np.load(f)
        if "T" not in d.files:
            continue
        P = d["P"].reshape(K, -1)
        T = d["T"].reshape(K, -1)
        RP, RT = risk(P), risk(T)
        sat_hi.append(float((RP > 0.9).mean()))
        sat_lo.append(float((RP < 0.1).mean()))
        spread.append(float(RP.std(axis=0).mean()))
        err.append(float(np.abs(RP - RT).mean()))
        for k in range(K):
            if RT[:, k].std() > 1e-4 and RP[:, k].std() > 1e-4:
                r, _ = spearmanr(RP[:, k], RT[:, k])
                if np.isfinite(r):
                    rho[k].append(r)
            dt = RT[3, k] - RT[7, k]
            dp = RP[3, k] - RP[7, k]
            if abs(dt) > 0.02:
                lat_n += 1
                lat_ok += int(np.sign(dt) == np.sign(dp))
    print(f"\n[{label}] n_samples={len(fs)}")
    print(f"  饱和: >0.9占比={np.mean(sat_hi)*100:.1f}%  <0.1占比={np.mean(sat_lo)*100:.1f}%  指令间spread(std)={np.mean(spread):.4f}")
    print(f"  |R_pred−R_true|均值={np.mean(err):.4f}")
    print("  与oracle风险的Spearman秩相关: " + "  ".join(f"k{k+1}={np.mean(rho[k]):+.3f}(n={len(rho[k])})" for k in range(K)))
    print(f"  横向左右判对率(|ΔR_true|>0.02): {lat_ok}/{lat_n} = {lat_ok/max(lat_n,1)*100:.1f}%")

analyze(sys.argv[1], sys.argv[2])
analyze(sys.argv[3], sys.argv[4])
