"""HiSAF V8 perception ops: LiDAR point cloud -> float BEV (pure torch, no IsaacLab).

Everything here is shared by (a) the simulated sensor path, (b) the analytic
oracle renderer that builds the K future supervision maps, and (c) a future
on-robot deployment (IMU-levelled point cloud -> same rasteriser). Keeping the
three on ONE code path is what makes the V6.1 advection decoder's
persistence property (pred_1 == C_t at init) hold under the new front end.

Grid convention (mirrors go2_avoidance_env._build_radar_bev_gaussian_observation):
    nodes  x_i = x_min + i * sx,  sx = (x_max - x_min) / (G - 1),  i = 0..G-1
    same for y; flat index = iy * G + ix   (row-major over (y, x)).

Float BEV definition (V8):
    occ[n]  = 1 if at least one valid point quantises to node n, else 0
    bev[n]  = max_m occ[m] * exp(-|p_n - p_m|^2 / (2 sigma^2))   for |p_n - p_m| <= cutoff
            = 0 otherwise
i.e. a gaussian of the distance transform of the point set, hard-cut at
`cutoff_sigmas * sigma` exactly like the V6 centre-gaussian (sigma, cutoff and
[0,1] range are unchanged, only WHAT is painted changes: sensed surface points
instead of privileged obstacle centres).

Implementation: separable max-dilation with 1-D gaussian weights over a
(2R+1)^2 window, then a hard threshold at the cutoff weight. For a node whose
nearest occupied node is within the cutoff, |dx|,|dy| <= R so the separable
max is exact; anything farther has weight < w_cut and is zeroed. Hence the
result equals the brute-force 2-D definition (verified in tests).
"""

from __future__ import annotations

import math

import torch


class V8BevGrid:
    """Immutable grid geometry + cached dilation weights (per device/dtype)."""

    def __init__(
        self,
        grid_size: int,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        sigma: float,
        cutoff_sigmas: float = 3.0,
    ):
        self.G = int(grid_size)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.sigma = float(sigma)
        self.cutoff = float(cutoff_sigmas) * float(sigma)
        self.sx = (self.x_max - self.x_min) / float(self.G - 1)
        self.sy = (self.y_max - self.y_min) / float(self.G - 1)
        # dilation radius in nodes along each axis (covers the circular cutoff)
        self.rx = int(math.floor(self.cutoff / self.sx + 1e-9))
        self.ry = int(math.floor(self.cutoff / self.sy + 1e-9))
        # weight at the cutoff distance; anything strictly below is zeroed
        self.w_cut = float(math.exp(-(self.cutoff ** 2) / (2.0 * self.sigma ** 2)))
        self._wcache: dict = {}
        self._nodes_cache: dict = {}

    def weights(self, device, dtype):
        key = (str(device), dtype)
        w = self._wcache.get(key)
        if w is None:
            kx = torch.arange(-self.rx, self.rx + 1, device=device, dtype=torch.float64) * self.sx
            ky = torch.arange(-self.ry, self.ry + 1, device=device, dtype=torch.float64) * self.sy
            wx = torch.exp(-(kx ** 2) / (2.0 * self.sigma ** 2)).to(dtype)
            wy = torch.exp(-(ky ** 2) / (2.0 * self.sigma ** 2)).to(dtype)
            w = (wx, wy)
            self._wcache[key] = w
        return w

    def nodes(self, device, dtype=torch.float32) -> torch.Tensor:
        """[G*G, 2] node centres (x, y), row-major over (y, x)."""
        key = (str(device), dtype)
        n = self._nodes_cache.get(key)
        if n is None:
            xs = torch.linspace(self.x_min, self.x_max, self.G, device=device, dtype=dtype)
            ys = torch.linspace(self.y_min, self.y_max, self.G, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            n = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
            self._nodes_cache[key] = n
        return n


def quantize_points(grid: V8BevGrid, pts: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Binary node occupancy from 2-D points.

    pts:   [N, R, 2] points in the BEV (robot yaw) frame, metres.
    valid: [N, R] bool; invalid entries are ignored.
    Returns occ [N, G, G] float32 in {0, 1}. A point lands on its nearest node;
    points farther than half a node spacing outside the window are dropped.
    """
    N, R = int(pts.shape[0]), int(pts.shape[1])
    G = grid.G
    dev = pts.device
    fx = (pts[..., 0] - grid.x_min) / grid.sx
    fy = (pts[..., 1] - grid.y_min) / grid.sy
    ix = torch.round(fx)
    iy = torch.round(fy)
    inside = (ix >= 0) & (ix <= G - 1) & (iy >= 0) & (iy <= G - 1)
    ok = valid & inside & torch.isfinite(fx) & torch.isfinite(fy)
    flat = (iy.clamp(0, G - 1) * G + ix.clamp(0, G - 1)).to(torch.long)
    # dump invalid points into a spare slot so we never scatter garbage
    flat = torch.where(ok, flat, torch.full_like(flat, G * G))
    occ = torch.zeros(N, G * G + 1, device=dev, dtype=torch.float32)
    occ.scatter_(1, flat, torch.ones(N, R, device=dev, dtype=torch.float32))
    return occ[:, : G * G].reshape(N, G, G)


def gaussian_max_dilate(grid: V8BevGrid, occ: torch.Tensor) -> torch.Tensor:
    """occ [N, G, G] in {0,1} -> float BEV [N, G, G] in [0, 1] (see module doc)."""
    N, G, _ = occ.shape
    wx, wy = grid.weights(occ.device, occ.dtype)
    rx, ry = grid.rx, grid.ry
    # along x (last dim)
    xp = torch.nn.functional.pad(occ, (rx, rx, 0, 0))
    out = torch.zeros_like(occ)
    for k in range(-rx, rx + 1):
        out = torch.maximum(out, wx[k + rx] * xp[:, :, rx + k : rx + k + G])
    # along y (middle dim)
    yp = torch.nn.functional.pad(out, (0, 0, ry, ry))
    out2 = torch.zeros_like(occ)
    for k in range(-ry, ry + 1):
        out2 = torch.maximum(out2, wy[k + ry] * yp[:, ry + k : ry + k + G, :])
    # hard circular cutoff (exactly reproduces the V6 3-sigma gate)
    out2 = torch.where(out2 >= grid.w_cut * (1.0 - 1e-6), out2, torch.zeros_like(out2))
    return out2.clamp(0.0, 1.0)


def points_to_float_bev(grid: V8BevGrid, pts: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[N, R, 2] points + [N, R] valid -> flat float BEV [N, G*G]."""
    occ = quantize_points(grid, pts, valid)
    bev = gaussian_max_dilate(grid, occ)
    return bev.reshape(int(pts.shape[0]), grid.G * grid.G)


def lidar_azimuths_rad(num_azimuths: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Azimuth j = j * 2pi / J, j = 0..J-1 (no duplicated wrap-around ray)."""
    J = int(num_azimuths)
    return torch.arange(J, device=device, dtype=dtype) * (2.0 * math.pi / float(J))


def analytic_cylinder_scan(
    azimuths_world: torch.Tensor,
    yaw: torch.Tensor,
    origin_b: torch.Tensor,
    centers_b: torch.Tensor,
    radii: torch.Tensor,
    valid: torch.Tensor,
    max_range: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-D ray/circle scan that reproduces the horizontal LiDAR rings.

    IsaacLab ray_alignment="yaw" rotates only the ray STARTS; ray directions stay
    world-fixed. So ray j points along world azimuth a_j, i.e. body azimuth
    a_j - yaw. Cylinders on flat ground reduce to circles for horizontal rays,
    and the first hit along each ray is the nearest circle intersection
    (occlusion included).

    azimuths_world: [J] world azimuths (rad)
    yaw:            [N] robot yaw (rad)
    origin_b:       [N, 2] sensor origin in the body frame (m)
    centers_b:      [N, S, 2] circle centres in the body frame (m)
    radii:          [S] or [N, S] circle radii (m)
    valid:          [N, S] bool
    Returns (hits_b [N, J, 2], ok [N, J]); hits are finite only where ok.
    """
    N = int(yaw.shape[0])
    J = int(azimuths_world.shape[0])
    ang = azimuths_world[None, :] - yaw[:, None]  # [N, J] body azimuth
    u = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)  # [N, J, 2]
    f = origin_b[:, None, :] - centers_b  # [N, S, 2]  (o - c)
    if radii.ndim == 1:
        r2 = (radii ** 2)[None, :].expand(N, -1)
    else:
        r2 = radii ** 2
    c = (f * f).sum(-1) - r2  # [N, S]  |f|^2 - r^2
    b = torch.einsum("njk,nsk->njs", u, f)  # [N, J, S]  u . f
    disc = b * b - c[:, None, :]
    ok = valid[:, None, :] & (disc >= 0.0) & (c[:, None, :] > 0.0)
    t = -b - torch.sqrt(disc.clamp_min(0.0))
    ok = ok & (t > 0.0) & (t <= float(max_range))
    t = torch.where(ok, t, torch.full_like(t, float("inf")))
    tmin = t.min(dim=-1).values  # [N, J]
    hit_ok = torch.isfinite(tmin)
    tsafe = torch.where(hit_ok, tmin, torch.zeros_like(tmin))
    hits = origin_b[:, None, :] + tsafe[..., None] * u
    return hits, hit_ok


# ----------------------------------------------------------------------------
# Brute-force references (tests / offline checks only; slow)
# ----------------------------------------------------------------------------


def reference_float_bev(grid: V8BevGrid, occ: torch.Tensor) -> torch.Tensor:
    """Direct 2-D definition: gaussian of distance-to-nearest-occupied-node, hard cutoff."""
    N, G, _ = occ.shape
    nodes = grid.nodes(occ.device, torch.float64)  # [G*G, 2]
    out = torch.zeros(N, G * G, device=occ.device, dtype=torch.float64)
    for n in range(N):
        idx = torch.nonzero(occ[n].reshape(-1) > 0.5, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        src = nodes[idx]  # [M, 2]
        d2 = ((nodes[:, None, :] - src[None, :, :]) ** 2).sum(-1)  # [G*G, M]
        dmin2 = d2.min(dim=1).values
        val = torch.exp(-dmin2 / (2.0 * grid.sigma ** 2))
        val = torch.where(dmin2 <= grid.cutoff ** 2 * (1.0 + 1e-9), val, torch.zeros_like(val))
        out[n] = val
    return out.reshape(N, G, G).to(occ.dtype)


def reference_scan_3d(
    azimuths_world: torch.Tensor,
    elevations_rad: torch.Tensor,
    yaw: float,
    sensor_b: torch.Tensor,
    sensor_z: float,
    centers_b: torch.Tensor,
    radii: torch.Tensor,
    heights: torch.Tensor,
    max_range: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-env 3-D ray cast against vertical cylinders (side + top + ground plane).

    Returns (hit_xy_b [E*J, 2], hit_z [E*J], hit_mask [E*J]) in body frame with
    z above ground. Used to confirm the 2-D reduction + z-band filter.
    """
    J = int(azimuths_world.shape[0])
    E = int(elevations_rad.shape[0])
    ang = azimuths_world[None, :] - yaw  # world azimuth -> body azimuth
    ca, sa = torch.cos(ang), torch.sin(ang)  # [1, J]
    ce, se = torch.cos(elevations_rad)[:, None], torch.sin(elevations_rad)[:, None]  # [E, 1]
    dx = (ce * ca).reshape(-1)
    dy = (ce * sa).reshape(-1)
    dz = (se * torch.ones_like(ca)).reshape(-1)
    R = E * J
    best_t = torch.full((R,), float("inf"), dtype=torch.float64)
    o = torch.tensor([sensor_b[0], sensor_b[1], sensor_z], dtype=torch.float64)
    for s in range(int(centers_b.shape[0])):
        cx, cy = float(centers_b[s, 0]), float(centers_b[s, 1])
        r, h = float(radii[s]), float(heights[s])
        fx, fy = o[0] - cx, o[1] - cy
        A = dx * dx + dy * dy
        B = 2.0 * (dx * fx + dy * fy)
        C = fx * fx + fy * fy - r * r
        disc = B * B - 4 * A * C
        okq = disc >= 0
        sq = torch.sqrt(disc.clamp_min(0))
        for sign in (-1.0, 1.0):
            t = (-B + sign * sq) / (2 * A)
            z = o[2] + t * dz
            ok = okq & (t > 1e-9) & (z >= 0.0) & (z <= h)
            best_t = torch.where(ok & (t < best_t), t, best_t)
        # top disc at z = h
        tt = (h - o[2]) / torch.where(dz.abs() < 1e-12, torch.full_like(dz, 1e-12), dz)
        px = o[0] + tt * dx - cx
        py = o[1] + tt * dy - cy
        okt = (tt > 1e-9) & (px * px + py * py <= r * r) & (dz.abs() >= 1e-12)
        best_t = torch.where(okt & (tt < best_t), tt, best_t)
    # ground plane z = 0
    tg = (0.0 - o[2]) / torch.where(dz.abs() < 1e-12, torch.full_like(dz, 1e-12), dz)
    okg = (tg > 1e-9) & (dz.abs() >= 1e-12)
    best_t = torch.where(okg & (tg < best_t), tg, best_t)
    mask = torch.isfinite(best_t) & (best_t <= max_range)
    tb = torch.where(mask, best_t, torch.zeros_like(best_t))
    hx = o[0] + tb * dx
    hy = o[1] + tb * dy
    hz = o[2] + tb * dz
    return torch.stack([hx, hy], dim=-1), hz, mask
