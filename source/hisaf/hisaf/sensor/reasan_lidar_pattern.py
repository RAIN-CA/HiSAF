"""REASAN风格水平LiDAR的射线图案,原样复刻自REASAN自己的
go2_lidar/sensor/lidar_pattern.py:ray_3d_3x180_parallel_1x_pattern。

这是REASAN迁移评估专用的新增传感器,不修改/不影响HiSAF自己原有的
height_scanner(向下的高度扫描BEV)。两者在同一个环境里并存。

已用真实代码核实几何定义(不是猜测的3个俯仰角扇面):
- 3圈完全水平的360度扫描环,分别叠在z=0.0/0.1/0.2m三个高度上
- 每圈180条射线,水平角度从-180到180度,每2度一条,方向z分量恒为0
- 这正是REASAN网络训练时,raycaster_measure在num_ray_centers=1配置下
  真正见过的射线布局,不是REASAN另一个"主传感器"(4x90,已确认训练时
  实际未被使用)的布局。
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
from isaaclab.utils import configclass


def reasan_ray_3x180_parallel_1x_pattern(
    cfg: "ReasanRay3x180PatternCfg", device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    vertical_offsets = torch.tensor([0.0, 0.1, 0.2])
    num_horizontal_angles = torch.tensor([180, 180, 180], dtype=torch.int32)

    horizontal_angles_rad = [
        torch.deg2rad(torch.linspace(-180.0, 180.0 - 360.0 / n, n))
        for n in num_horizontal_angles
    ]

    v_angles = [torch.tensor([0] * int(n)) for n in num_horizontal_angles]
    v_angles = torch.cat(v_angles, dim=0)
    h_angles = torch.cat(horizontal_angles_rad, dim=0)

    x = torch.cos(v_angles) * torch.cos(h_angles)
    y = torch.cos(v_angles) * torch.sin(h_angles)
    z = torch.sin(v_angles)

    ray_directions = torch.stack([x, y, z], dim=-1).reshape(-1, 3).to(device)

    ray_starts = torch.zeros_like(ray_directions).to(device)
    ray_starts[:, 2] = (
        torch.tensor(
            [[vertical_offsets[i]] * int(num_horizontal_angles[i]) for i in range(len(vertical_offsets))]
        )
        .flatten()
        .to(device)
    )

    return ray_starts, ray_directions


@configclass
class ReasanRay3x180PatternCfg(PatternBaseCfg):
    func: Callable = reasan_ray_3x180_parallel_1x_pattern
