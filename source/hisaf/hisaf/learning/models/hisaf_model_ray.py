"""Ray-history MLP policy for the retrained baselines (REASAN-architecture-style input), 2026-09-03.

Stateless shared actor-critic on the 2198-D ray observation (hisaf.baselines.ray_policy_env):
    [12 x 180 rays] -> per-frame MLP encoder (shared weights) -> concat 12 x 64
    + [12 x 3 velocity history] + [goal polar 2] -> trunk MLP 512-256-128 -> policy (num_actions) / value (1)
The 12-frame stack plays the role of REASAN's LSTM memory (HiSAF's whole pipeline is stateless per step).
Registered as HISAF_MODEL_TYPE = ray_mlp | c2_ray | reasan_arch (registry.py untouched, self-registration).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder

RAY_N = 180
RAY_HIST = 12
VEL_FLAT = 36
GOAL_DIM = 2
RAY_OBS = RAY_HIST * RAY_N + VEL_FLAT + GOAL_DIM


class HiSAFRayMLPModel(HiSAFSharedModelBase):
    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        self.ray_n, self.ray_hist, self.vel_flat, self.goal_dim = RAY_N, RAY_HIST, VEL_FLAT, GOAL_DIM
        self.obs_dim_expected = RAY_OBS
        frame_out = 64
        self.frame_encoder = MLPFrameEncoder(frame_dim=RAY_N, hidden_dim=128, out_dim=frame_out)
        self.trunk = nn.Sequential(
            nn.Linear(RAY_HIST * frame_out + VEL_FLAT + GOAL_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.policy_layer = nn.Linear(128, self.num_actions)
        self.value_layer = nn.Linear(128, 1)
        n_params = sum(p.numel() for p in self.parameters())
        print(f"[HiSAF][RayMLP] obs={RAY_OBS} actions={self.num_actions} params={n_params/1e6:.2f}M")

    def split_states(self, states: torch.Tensor):
        states = states.float()
        if states.ndim == 1:
            states = states.unsqueeze(0)
        elif states.ndim > 2:
            states = states.reshape(states.shape[0], -1)
        if states.shape[-1] < self.obs_dim_expected:
            raise RuntimeError(f"[HiSAF][RayMLP] expected obs dim >= {self.obs_dim_expected}, got {states.shape[-1]}")
        states = states[:, : self.obs_dim_expected]
        rays = states[:, : RAY_HIST * RAY_N].reshape(states.shape[0], RAY_HIST, RAY_N)
        vel = states[:, RAY_HIST * RAY_N : RAY_HIST * RAY_N + VEL_FLAT]
        goal = states[:, RAY_HIST * RAY_N + VEL_FLAT : RAY_HIST * RAY_N + VEL_FLAT + GOAL_DIM]
        return rays, vel, goal

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        rays, vel, goal = self.split_states(states)
        f = self.frame_encoder(rays).reshape(rays.shape[0], -1)
        return self.trunk(torch.cat([f, vel, goal], dim=-1))


# --- self-registration (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k in ("ray_mlp", "c2_ray", "reasan_arch"):
    _hisaf_registry._MODEL_REGISTRY[_k] = HiSAFRayMLPModel
