"""Fourth ray-alignment mode for MultiMeshRayCaster: ray STARTS *and* DIRECTIONS follow body yaw only.

Ported (same semantics, same class/field names) from the user's own
REASAN_migrate/go2_lidar_migrate/sensor/multi_mesh_ray_caster_yaw_rotate.py -- the sensor the
REASAN stage-2 filter checkpoint was trained with (params/env.yaml: ray_alignment=yaw,
rotate_yaw_directions=true), which in turn reproduces the original REASAN
raycaster_dynamic.py attach_yaw_only=True + attach_yaw_only_rotate=True (lines 361-364).

Verified against IsaacLab 2.3.2 (isaaclab 0.54.3, same install in env_isaaclab / env_reasan_migrate):
  * RayCaster._update_ray_infos(): with ray_alignment="yaw" only ray starts are yaw-rotated,
    "directions are not rotated" (ray_directions_w = self.ray_directions[env_ids]) and the
    result is stored in self._ray_directions_w[env_ids];
  * MultiMeshRayCaster._update_buffers_impl(): calls self._update_ray_infos(env_ids) first and
    then raycasts self._ray_directions_w[env_ids] -> post-rotating that buffer here is sufficient;
  * MultiMeshRayCaster._initialize_rays_impl(): allocates ray_mesh_ids as (N, R, 1) although
    raycast_dynamic_meshes() returns (N, R); the 2-D re-allocation below is only active when
    update_mesh_ids=True (HiSAF's REASAN sensor keeps it False).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_yaw


@configclass
class MultiMeshRayCasterYawRotateCfg(MultiMeshRayCasterCfg):
    """MultiMeshRayCasterCfg + one switch. class_type is assigned after the sensor class below."""

    class_type: type = None
    rotate_yaw_directions: bool = False
    """Also rotate ray DIRECTIONS by the sensor yaw (roll/pitch ignored). Only used when
    ray_alignment == "yaw". False reproduces the stock IsaacLab behaviour exactly."""


class MultiMeshRayCasterYawRotate(MultiMeshRayCaster):
    """Stock yaw alignment for the starts, plus yaw-only rotation of the directions."""

    cfg: MultiMeshRayCasterYawRotateCfg

    def _update_ray_infos(self, env_ids: Sequence[int]):
        super()._update_ray_infos(env_ids)
        if self.cfg.rotate_yaw_directions and self.cfg.ray_alignment == "yaw":
            quat_w = self._data.quat_w[env_ids]
            self._ray_directions_w[env_ids] = quat_apply_yaw(
                quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids]
            )

    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        if self.cfg.update_mesh_ids:
            self._data.ray_mesh_ids = torch.zeros(
                self._num_envs, self.num_rays, device=self.device, dtype=torch.int16
            )


MultiMeshRayCasterYawRotateCfg.class_type = MultiMeshRayCasterYawRotate
