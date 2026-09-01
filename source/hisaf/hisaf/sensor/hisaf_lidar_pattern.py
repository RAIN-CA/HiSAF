"""HiSAF V8 LiDAR ray pattern: J azimuths x E elevation rings from the sensor origin.

Why a custom pattern instead of isaaclab LidarPatternCfg:
  * the 360-degree wrap handling of lidar_pattern changed between IsaacLab
    releases (issue #4430 / PR #4452), so the exact azimuth set is version
    dependent; here azimuth j = j * 360 / J (j = 0..J-1), never duplicated;
  * the analytic oracle renderer (hisaf.perception.v8_bev.analytic_cylinder_scan)
    must use the SAME azimuths as the sensor. Both call
    hisaf.perception.v8_bev.lidar_azimuths_rad.

Alignment note (verified against IsaacLab 2.3.2 ray_caster.py, ray_alignment
"yaw"): only the ray STARTS are yaw-rotated; ray DIRECTIONS stay world-fixed.
For a full 360-degree uniform pattern that is just a phase shift, i.e. an
IMU-levelled scan whose ring phase is world-locked. The analytic renderer
reproduces exactly that (body azimuth = world azimuth - yaw).

Ray order: elevation-major, then azimuth: index = e * J + j.
Directions: x = cos(el) cos(az), y = cos(el) sin(az), z = sin(el).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
from isaaclab.utils import configclass

from hisaf.perception.v8_bev import lidar_azimuths_rad


def hisaf_lidar_pattern(cfg: "HisafLidarPatternCfg", device: str) -> tuple[torch.Tensor, torch.Tensor]:
    az = lidar_azimuths_rad(int(cfg.num_azimuths), dtype=torch.float32)  # [J]
    el = torch.deg2rad(torch.tensor([float(v) for v in cfg.elevations_deg], dtype=torch.float32))  # [E]
    e_grid, a_grid = torch.meshgrid(el, az, indexing="ij")  # [E, J]
    x = torch.cos(e_grid) * torch.cos(a_grid)
    y = torch.cos(e_grid) * torch.sin(a_grid)
    z = torch.sin(e_grid)
    ray_directions = torch.stack([x, y, z], dim=-1).reshape(-1, 3).to(device)
    ray_starts = torch.zeros_like(ray_directions)
    return ray_starts, ray_directions


@configclass
class HisafLidarPatternCfg(PatternBaseCfg):
    """360-degree multi-ring LiDAR pattern (see module docstring)."""

    func: Callable = hisaf_lidar_pattern
    num_azimuths: int = 360
    elevations_deg: tuple[float, ...] = (-3.0, 0.0, 3.0)
