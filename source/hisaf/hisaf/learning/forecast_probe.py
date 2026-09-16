"""Per-horizon forecast-quality probe (2026-09-15, eval-only, env-var gated).

Compares three forecasts of the future ego-frame BEV THROUGH THE SAME MAP INTERFACE
(the K x num_cells tensor that feeds the risk vector and the future tokens):

  learned      the model's advected occupancy rollout (_last_future_frame_pred)
  persistence  the current frame held constant over the horizon (static-world assumption)
  constvel     the current frame advected by a displacement estimated from the last two
               history frames after removing ego motion, pushed through the model's own
               _v61_advect operator, so only the FLOW SOURCE differs from 'learned'

Target: the BEV actually observed k rollout steps later, warped back into the
prediction-time robot frame - the same construction train_bevsup.py uses for its
supervision targets (q = R(th_u)^T (R(th_t) p + o_t - o_u), bilinear, align_corners).

Reported per horizon k: MSE over in-window cells, IoU at 0.5, target occupancy mass.
"""
import math
import torch


class ForecastProbe:
    def __init__(self, model, k_steps, interval_steps, num_cells, extent, device, max_envs=128):
        self.model = model
        self.K = int(k_steps)
        self.itv = int(interval_steps)
        self.cells = int(num_cells)
        self.G = int(round(self.cells ** 0.5))
        self.xmin, self.xmax, self.ymin, self.ymax = [float(v) for v in extent]
        self.device = device
        self.max_envs = int(max_envs)
        self.records = {}                     # step -> dict
        self.acc = {}                         # (method, k) -> [sse, cells, inter, union, n]
        self.acc_dyn = {}                     # (method, k) -> [sse, cells, inter, union] on changed cells
        self.tgt_mass = {}                    # k -> [sum, n]
        self.disp_mag = [0.0, 0]              # mean |estimated displacement| per interval
        self._pts = None
        self._prev = None                     # (frame, pose) of the previous step
        self._inj_prev = None                 # same, for the injection path

    # ---- geometry helpers -------------------------------------------------
    def _grid_pts(self, ref):
        if self._pts is None or not self._pts.device == ref.device:
            xs = torch.linspace(self.xmin, self.xmax, self.G, device=ref.device, dtype=ref.dtype)
            ys = torch.linspace(self.ymin, self.ymax, self.G, device=ref.device, dtype=ref.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self._pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        return self._pts

    def warp(self, flat_u, pose_t, pose_u):
        """Express a frame given in frame_u inside frame_t. Returns (warped, in_window)."""
        B = int(flat_u.shape[0])
        p = self._grid_pts(flat_u)
        a = pose_t[:, 2] - pose_u[:, 2]
        ca, sa = torch.cos(a).unsqueeze(1), torch.sin(a).unsqueeze(1)
        cu, su = torch.cos(pose_u[:, 2]), torch.sin(pose_u[:, 2])
        dx, dy = pose_t[:, 0] - pose_u[:, 0], pose_t[:, 1] - pose_u[:, 1]
        tx = (cu * dx + su * dy).unsqueeze(1)
        ty = (-su * dx + cu * dy).unsqueeze(1)
        px, py = p[:, 0].unsqueeze(0), p[:, 1].unsqueeze(0)
        qx = ca * px - sa * py + tx
        qy = sa * px + ca * py + ty
        sx = max(self.xmax - self.xmin, 1e-6)
        sy = max(self.ymax - self.ymin, 1e-6)
        qxn = 2.0 * (qx - self.xmin) / sx - 1.0
        qyn = 2.0 * (qy - self.ymin) / sy - 1.0
        in_win = ((qxn.abs() <= 1.0) & (qyn.abs() <= 1.0)).to(flat_u.dtype)
        grid = torch.stack([qxn, qyn], dim=-1).reshape(B, self.G, self.G, 2)
        warped = torch.nn.functional.grid_sample(
            flat_u.reshape(B, 1, self.G, self.G), grid,
            mode="bilinear", padding_mode="zeros", align_corners=True)
        return warped.reshape(B, self.cells), in_win

    # ---- constant-velocity forecast --------------------------------------
    def const_vel(self, cur, prev_in_cur):
        """Displacement per rollout step, then advect with the model's own operator.

        The displacement is the centroid shift inside a window around the strongest
        change: static content cancels once ego motion is removed, so the window holds
        the mover at both times and the two masked centroids differ by exactly its rigid
        displacement. (Centroids of the raw difference lobes are biased by the blob
        diameter and must not be used - that variant scored worse than persistence.)
        """
        B = int(cur.shape[0])
        d = cur - prev_in_cur
        amp = d.abs().reshape(B, self.G, self.G)
        peak = amp.reshape(B, -1).argmax(dim=1)
        r0 = (peak // self.G).to(cur.dtype)
        c0 = (peak % self.G).to(cur.dtype)
        rr = torch.arange(self.G, device=cur.device, dtype=cur.dtype).reshape(1, self.G, 1)
        cc = torch.arange(self.G, device=cur.device, dtype=cur.dtype).reshape(1, 1, self.G)
        rad = float(getattr(self, "cv_window_cells", 5))
        mask = (((rr - r0.reshape(B, 1, 1)).abs() <= rad)
                & ((cc - c0.reshape(B, 1, 1)).abs() <= rad)).to(cur.dtype).reshape(B, self.cells)
        peak_amp = amp.reshape(B, -1).max(dim=1).values.reshape(B, 1)
        p = self._grid_pts(cur)
        a_now, a_prev = cur * mask, prev_in_cur * mask
        w_now = a_now.sum(dim=1, keepdim=True)
        w_prev = a_prev.sum(dim=1, keepdim=True)
        disp = (a_now @ p) / w_now.clamp(min=1e-6) - (a_prev @ p) / w_prev.clamp(min=1e-6)
        weak = ((w_now < 0.5) | (w_prev < 0.5) | (peak_amp < 0.35))
        disp = torch.where(weak, torch.zeros_like(disp), disp)   # no evidence -> persistence
        lim = 0.5 * min(self.xmax - self.xmin, self.ymax - self.ymin) / max(self.K, 1)
        disp = disp.clamp(-lim, lim)
        g = int(getattr(self.model, "v61_flow_grid", 8))
        ks = torch.arange(1, self.K + 1, device=cur.device, dtype=cur.dtype).reshape(1, self.K, 1, 1, 1)
        flow = disp.reshape(B, 1, 2, 1, 1) * ks
        flow = flow.expand(B, self.K, 2, g, g).contiguous()
        alpha = torch.full((B, self.K, 1, g, g), 6.0, device=cur.device, dtype=cur.dtype)
        # only the moving content travels; everything outside the change mask is static
        dyn = cur * mask
        stat = cur * (1.0 - mask)
        adv = self.model._v61_advect(dyn, flow, alpha)
        pred = torch.maximum(stat.unsqueeze(1).expand_as(adv), adv).clamp(0.0, 1.0)
        return pred, disp

    # ---- injection mode: build maps to feed the frozen policy --------------
    def cv_maps(self, obs, pose):
        """Constant-velocity forecast for ALL envs, for injection via _hisaf_external_maps."""
        cur = obs[:, : self.cells].float().clamp(0.0, 1.0)
        pose = pose.float()
        if self._inj_prev is None:
            out = cur.unsqueeze(1).expand(-1, self.K, -1).contiguous()
        else:
            pf, pp = self._inj_prev
            prev_in_cur, _ = self.warp(pf, pose, pp)
            out, _ = self.const_vel(cur, prev_in_cur)
        self._inj_prev = (cur, pose)
        return out

    def persist_maps(self, obs):
        cur = obs[:, : self.cells].float().clamp(0.0, 1.0)
        return cur.unsqueeze(1).expand(-1, self.K, -1).contiguous()

    # ---- per-step entry point --------------------------------------------
    def step(self, step_idx, obs, pose, ext=None):
        n = min(int(obs.shape[0]), self.max_envs)
        cur = obs[:n, : self.cells].float().clamp(0.0, 1.0)
        pose = pose[:n].float()
        learned = getattr(self.model, "_last_future_frame_pred", None)
        learned = None if learned is None else learned[:n].float().clamp(0.0, 1.0)
        if self._prev is None:
            cv = cur.unsqueeze(1).expand(-1, self.K, -1).contiguous()
            disp = torch.zeros(n, 2, device=cur.device)
        else:
            pf, pp = self._prev
            m = min(n, int(pf.shape[0]))
            prev_in_cur, _ = self.warp(pf[:m], pose[:m], pp[:m])
            cv, disp = self.const_vel(cur[:m], prev_in_cur)
            if m < n:
                pad = cur[m:].unsqueeze(1).expand(-1, self.K, -1)
                cv = torch.cat([cv, pad], dim=0)
                disp = torch.cat([disp, torch.zeros(n - m, 2, device=cur.device)], dim=0)
        self.disp_mag[0] += float(disp.norm(dim=1).mean()); self.disp_mag[1] += 1
        self._prev = (cur, pose)
        ext_n = None if ext is None else ext[:n].float().clamp(0.0, 1.0)
        self.records[step_idx] = {"cur": cur, "pose": pose, "learned": learned, "cv": cv, "disp": disp, "ext": ext_n}
        for k in range(1, self.K + 1):
            src = self.records.get(step_idx - k * self.itv)
            if src is None:
                continue
            tgt, in_win = self.warp(cur, src["pose"], pose)
            tgt = tgt.clamp(0.0, 1.0)
            preds = {"persistence": src["cur"], "constvel": src["cv"][:, k - 1]}
            if src["learned"] is not None:
                preds["learned"] = src["learned"][:, k - 1]
            if src.get("ext") is not None:
                preds["gt_future"] = src["ext"][:, k - 1]
            # cells the forecast must get right BEYOND assuming stasis: everything that
            # actually changed between the prediction frame and the realised future
            dyn = (((tgt - src["cur"]).abs() > 0.5).to(tgt.dtype) * in_win)
            for name, pr in preds.items():
                d = (pr - tgt) * in_win
                a = self.acc.setdefault((name, k), [0.0, 0.0, 0.0, 0.0, 0])
                a[0] += float(d.pow(2).sum())
                a[1] += float(in_win.sum())
                pb = ((pr > 0.5) & (in_win > 0)).float()
                tb = ((tgt > 0.5) & (in_win > 0)).float()
                a[2] += float((pb * tb).sum())
                a[3] += float((pb + tb - pb * tb).sum())
                a[4] += int(pr.shape[0])
                ad = self.acc_dyn.setdefault((name, k), [0.0, 0.0, 0.0, 0.0])
                ad[0] += float(((pr - tgt) * dyn).pow(2).sum())
                ad[1] += float(dyn.sum())
                pbd, tbd = pb * dyn, tb * dyn
                ad[2] += float((pbd * tbd).sum())
                ad[3] += float((pbd + tbd - pbd * tbd).sum())
            t = self.tgt_mass.setdefault(k, [0.0, 0])
            t[0] += float((tgt > 0.5).float().sum() / max(tgt.shape[0], 1))
            t[1] += 1
        stale = step_idx - (self.K + 1) * self.itv
        self.records.pop(stale, None)

    # ---- output -----------------------------------------------------------
    def summary(self):
        out = {}
        for (name, k), a in sorted(self.acc.items()):
            out[f"{name}_k{k}"] = {
                "mse": a[0] / max(a[1], 1.0),
                "iou": a[2] / max(a[3], 1e-6),
                "samples": a[4],
            }
        for (name, k), a in sorted(self.acc_dyn.items()):
            out[f"{name}_k{k}_dyn"] = {"mse": a[0] / max(a[1], 1.0), "iou": a[2] / max(a[3], 1e-6)}
        for k, t in sorted(self.tgt_mass.items()):
            out[f"target_k{k}"] = {"occupied_cells_mean": t[0] / max(t[1], 1)}
        out["cv_displacement_m_per_interval"] = self.disp_mag[0] / max(self.disp_mag[1], 1)
        return out

    def table(self):
        lines = ["horizon   learned mse / IoU      persistence mse / IoU    constvel mse / IoU    gt-future mse / IoU   tgt cells"]
        for k in range(1, self.K + 1):
            row = f"k={k} ({0.2 * k:.1f}s)".ljust(10)
            for name in ("learned", "persistence", "constvel", "gt_future"):
                a = self.acc.get((name, k))
                row += (f"{a[0] / max(a[1], 1.0):8.4f} / {a[2] / max(a[3], 1e-6):5.3f}     " if a else "      -           ")
            t = self.tgt_mass.get(k)
            row += f"{(t[0] / max(t[1], 1)):7.1f}" if t else "     -"
            lines.append(row)
        lines.append("")
        lines.append("changed cells only (what a forecast must get right beyond assuming stasis)")
        lines.append("horizon   learned mse / IoU      persistence mse / IoU    constvel mse / IoU    gt-future mse / IoU   changed cells")
        for k in range(1, self.K + 1):
            row = f"k={k} ({0.2 * k:.1f}s)".ljust(10)
            for name in ("learned", "persistence", "constvel", "gt_future"):
                a = self.acc_dyn.get((name, k))
                row += (f"{a[0] / max(a[1], 1.0):8.4f} / {a[2] / max(a[3], 1e-6):5.3f}     " if a else "      -           ")
            a = self.acc_dyn.get(("learned", k)); b = self.acc.get(("learned", k))
            row += f"{(a[1] / max(b[4], 1)):7.1f}" if (a and b) else "     -"
            lines.append(row)
        lines.append(f"mean |estimated displacement| = {self.disp_mag[0] / max(self.disp_mag[1], 1):.3f} m per 0.2 s interval")
        return "\n".join(lines)
