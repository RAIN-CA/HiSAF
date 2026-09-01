"""Per-shot R[9,K] readout for FigCam npz shots (offline, exact disc math).

Prints, per shot, the command risks the policy saw (from P) next to the
oracle risks (from T), focusing on forward vs lateral discrimination at
k=2 and k=4. Usage: python3 shot_risk_table.py SHOT_DIR
"""

import glob
import os
import sys

import numpy as np

G = 32
K = 5
lin = np.linspace(-2.0, 2.0, G)
gy, gx = np.meshgrid(lin, lin, indexing="ij")
cells = np.stack([gx.ravel(), gy.ravel()], -1)
vels = np.array([[0, 0], [2, 0], [2, 0.8], [0, 0.8], [-2, 0.8],
                 [-2, 0], [-2, -0.8], [0, -0.8], [2, -0.8]], dtype=np.float64)
names = ["stay", "fwd", "fwdL", "left", "bwdL", "bwd", "bwdR", "right", "fwdR"]
masks = np.zeros((9, K, G * G))
counts = np.zeros((9, K))
for d in range(9):
    for k in range(K):
        c = vels[d] * 0.2 * (k + 1)
        m = (np.linalg.norm(cells - c, axis=-1) <= 0.45).astype(np.float64)
        masks[d, k] = m
        counts[d, k] = max(m.sum(), 1.0)

def risk(P):
    return np.einsum("kc,dkc->dk", P, masks) / counts

for f in sorted(glob.glob(os.path.join(sys.argv[1], "shot_*.npz"))):
    d = np.load(f)
    if "P" not in d.files or "T" not in d.files:
        continue
    RP = risk(d["P"].reshape(K, -1))
    RT = risk(d["T"].reshape(K, -1))
    print(f"\n== {os.path.basename(f)} ==")
    for k in (1, 3):
        pr = " ".join(f"{names[i]}={RP[i,k]:.2f}" for i in (1, 3, 7, 0))
        tr = " ".join(f"{names[i]}={RT[i,k]:.2f}" for i in (1, 3, 7, 0))
        pk = names[int(RP[:, k].argmin())]
        tk = names[int(RT[:, k].argmin())]
        print(f"  k={k+1}(t+{(k+1)*0.2:.1f}s)  策略所见: {pr}  argmin={pk}")
        print(f"              oracle真值: {tr}  argmin={tk}")
