"""Ridge-regress obstacle velocity (frame_t) from the model's hidden state.

Reads the HISAF_VELPROBE npz (H hidden, V vel_b, P pos_b, A active), keeps
rows with an active primary obstacle inside the BEV window, splits 80/20,
standardizes H on train, and reports validation R^2 for vx / vy / speed plus
a shuffled-label control (should sit near 0).
Usage: python3 velprobe_regress.py NPZ_PATH
"""

import sys

import numpy as np

d = np.load(sys.argv[1])
H, V, P, A = d["H"], d["V"], d["P"], d["A"].astype(bool)
inw = A & (np.abs(P[:, 0]) <= 2.0) & (np.abs(P[:, 1]) <= 2.0)
H, V = H[inw], V[inw]
n = H.shape[0]
print(f"rows total={A.shape[0]} usable(active+in-window)={n} hidden_dim={H.shape[1]}")
rng = np.random.default_rng(0)
idx = rng.permutation(n)
tr, va = idx[: int(0.8 * n)], idx[int(0.8 * n) :]
mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-6
Ht, Hv = (H[tr] - mu) / sd, (H[va] - mu) / sd
Ht = np.concatenate([Ht, np.ones((Ht.shape[0], 1))], 1)
Hv = np.concatenate([Hv, np.ones((Hv.shape[0], 1))], 1)

def ridge_r2(y_tr, y_va, lam=10.0):
    w = np.linalg.solve(Ht.T @ Ht + lam * np.eye(Ht.shape[1]), Ht.T @ y_tr)
    pred = Hv @ w
    ss_res = ((y_va - pred) ** 2).sum()
    ss_tot = ((y_va - y_va.mean()) ** 2).sum()
    return 1.0 - ss_res / max(ss_tot, 1e-9)

r2x = ridge_r2(V[tr, 0], V[va, 0])
r2y = ridge_r2(V[tr, 1], V[va, 1])
spd = np.linalg.norm(V, axis=1)
r2s = ridge_r2(spd[tr], spd[va])
Vsh = V[rng.permutation(n)]
r2c = ridge_r2(Vsh[tr, 0], Vsh[va, 0])
print(f"R2(vx)={r2x:.3f}  R2(vy)={r2y:.3f}  R2(speed)={r2s:.3f}  shuffled-control={r2c:.3f}")
print("判读: <0.3 表征缺速度(修输入侧); >0.6 速度在但解码器没用(修解码头); 中间=双修")
