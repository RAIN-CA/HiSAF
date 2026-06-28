from __future__ import annotations

import os

import torch
import torch.nn as nn

from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.utils.spaces.torch import unflatten_tensorized_space

from .base import MLPFrameEncoder


class HiSAFE2ELocomotionSharedModel(GaussianMixin, DeterministicMixin, Model):
    """
    E2E locomotion-oriented shared actor-critic model.

    This model is intentionally added as a separate model family so the current
    baseline route can remain unchanged.

    Supported observation layout:

        [BEV history, goal polar, optional road state, optional proprio / task prefix]

    Current baseline compatibility:
        obs_dim = 3074
        BEV history = 12 x 16 x 16 = 3072
        goal polar = 2
        road_dim = 0
        prefix_dim = 0

    Future E2E locomotion task can use:
        road_dim = 2 for local_y_norm and road_margin_norm
        prefix_dim > 0 for proprioception / previous joint action / command
        action_dim = 12 for Go2 low-level joint action or residual action

    The output dimension is inferred from action_space, so the same model can
    smoke-test on the existing 16D baseline action space and later run on a 12D
    E2E locomotion task.
    """

    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)

        GaussianMixin.__init__(
            self,
            clip_actions=True,
            clip_log_std=True,
            min_log_std=-20.0,
            max_log_std=2.0,
            reduction="sum",
            role="policy",
        )
        DeterministicMixin.__init__(self, clip_actions=False, role="value")

        self.grid_size = int(os.environ.get("HISAF_E2E_GRID_SIZE", "16"))
        self.history_len = int(os.environ.get("HISAF_E2E_HISTORY_LEN", "12"))
        self.goal_dim = int(os.environ.get("HISAF_E2E_GOAL_DIM", "2"))
        self.road_dim = int(os.environ.get("HISAF_E2E_ROAD_DIM", "0"))

        self.num_cells = self.grid_size * self.grid_size
        self.bev_flat_dim = self.history_len * self.num_cells

        self.obs_dim = self._infer_flat_obs_dim(observation_space)
        self.prefix_dim = self.obs_dim - self.bev_flat_dim - self.goal_dim - self.road_dim

        if self.prefix_dim < 0:
            raise RuntimeError(
                "HiSAFE2ELocomotionSharedModel observation dimension is too small: "
                f"obs_dim={self.obs_dim}, expected at least "
                f"bev_flat_dim={self.bev_flat_dim} + goal_dim={self.goal_dim} + road_dim={self.road_dim}"
            )

        self.frame_embed_dim = 128
        self.bev_latent_dim = 128
        self.goal_latent_dim = 32
        self.road_latent_dim = 16 if self.road_dim > 0 else 0
        self.prefix_latent_dim = 64 if self.prefix_dim > 0 else 0
        self.hidden_dim = 192

        self.frame_encoder = MLPFrameEncoder(
            frame_dim=self.num_cells,
            hidden_dim=128,
            out_dim=self.frame_embed_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.frame_embed_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.time_embed = nn.Parameter(torch.zeros(1, self.history_len, self.frame_embed_dim))

        self.bev_pool = nn.Sequential(
            nn.LayerNorm(self.frame_embed_dim),
            nn.Linear(self.frame_embed_dim, self.bev_latent_dim),
            nn.ELU(),
        )

        self.goal_encoder = nn.Sequential(
            nn.Linear(self.goal_dim, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, self.goal_latent_dim),
            nn.ELU(),
        )

        if self.road_dim > 0:
            self.road_encoder = nn.Sequential(
                nn.Linear(self.road_dim, 32),
                nn.LayerNorm(32),
                nn.ELU(),
                nn.Linear(32, self.road_latent_dim),
                nn.ELU(),
            )
        else:
            self.road_encoder = None

        if self.prefix_dim > 0:
            self.prefix_encoder = nn.Sequential(
                nn.Linear(self.prefix_dim, 128),
                nn.LayerNorm(128),
                nn.ELU(),
                nn.Linear(128, self.prefix_latent_dim),
                nn.ELU(),
            )
        else:
            self.prefix_encoder = None

        fused_dim = (
            self.bev_latent_dim
            + self.goal_latent_dim
            + self.road_latent_dim
            + self.prefix_latent_dim
        )

        self.shared = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(self.hidden_dim, self.num_actions)
        self.value_layer = nn.Linear(self.hidden_dim, 1)

        self.log_std_parameter = nn.Parameter(
            torch.full(size=(self.num_actions,), fill_value=-0.5),
            requires_grad=True,
        )

        self._shared_output = None

        print(
            "[HiSAF][E2E] Model initialized:",
            f"obs_dim={self.obs_dim}",
            f"prefix_dim={self.prefix_dim}",
            f"bev_flat_dim={self.bev_flat_dim}",
            f"goal_dim={self.goal_dim}",
            f"road_dim={self.road_dim}",
            f"num_actions={self.num_actions}",
        )

    @staticmethod
    def _infer_flat_obs_dim(space) -> int:
        shape = getattr(space, "shape", None)
        if shape is None:
            raise RuntimeError(f"Cannot infer observation dimension from space={space}")

        dim = 1
        for s in shape:
            dim *= int(s)
        return int(dim)

    def split_states(self, states: torch.Tensor):
        states = states.float()

        if states.ndim == 1:
            states = states.unsqueeze(0)
        elif states.ndim > 2:
            states = states.reshape(states.shape[0], -1)

        if states.shape[-1] < self.obs_dim:
            raise RuntimeError(
                f"HiSAF E2E model expected obs dim >= {self.obs_dim}, got {states.shape[-1]}, "
                f"shape={tuple(states.shape)}"
            )

        states = states[:, : self.obs_dim]

        cursor = 0

        # Keep BEV first for compatibility with the existing HiSAF baseline task.
        bev_history = states[:, cursor : cursor + self.bev_flat_dim]
        cursor += self.bev_flat_dim
        bev_history = bev_history.reshape(states.shape[0], self.history_len, self.num_cells)

        goal = states[:, cursor : cursor + self.goal_dim]
        cursor += self.goal_dim

        if self.road_dim > 0:
            road = states[:, cursor : cursor + self.road_dim]
            cursor += self.road_dim
        else:
            road = None

        if self.prefix_dim > 0:
            prefix = states[:, cursor : cursor + self.prefix_dim]
        else:
            prefix = None

        return prefix, bev_history, goal, road

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        prefix, bev_history, goal, road = self.split_states(states)

        # Env stores BEV newest-first. Flip to oldest-first for temporal encoding.
        bev_history = torch.flip(bev_history, dims=[1])

        frame_feat = self.frame_encoder(bev_history)
        temporal_feat = self.temporal_encoder(frame_feat + self.time_embed)
        bev_feat = self.bev_pool(temporal_feat[:, -1])

        goal_feat = self.goal_encoder(goal)

        feats = [bev_feat, goal_feat]

        if self.prefix_encoder is not None and prefix is not None:
            feats.append(self.prefix_encoder(prefix))

        if self.road_encoder is not None and road is not None:
            feats.append(self.road_encoder(road))

        z = torch.cat(feats, dim=-1)
        return self.shared(z)

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        if role == "value":
            return DeterministicMixin.act(self, inputs, role)
        raise ValueError(f"Unknown role: {role}")

    def compute(self, inputs, role=""):
        if role == "policy":
            states = unflatten_tensorized_space(self.observation_space, inputs.get("states"))
            z = self.encode(states)
            self._shared_output = z
            output = self.policy_layer(z)
            return output, self.log_std_parameter, {}

        if role == "value":
            if self._shared_output is None:
                states = unflatten_tensorized_space(self.observation_space, inputs.get("states"))
                z = self.encode(states)
            else:
                z = self._shared_output

            self._shared_output = None
            value = self.value_layer(z)
            return value, {}

        raise ValueError(f"Unknown role: {role}")
