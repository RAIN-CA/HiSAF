import os
import torch
import torch.nn as nn

from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.utils.spaces.torch import unflatten_tensorized_space


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return int(default)
    return int(value)


class HiSAFSharedModelBase(GaussianMixin, DeterministicMixin, Model):
    """
    Base shared actor-critic model for HiSAF.

    Observation layout:
        states[:, :3072]     -> 12 x 16 x 16 BEV history, newest-first
        states[:, 3072:3074] -> goal polar features

    Policy output:
        16D continuous action:
          [0:9]  direction classes
          [9:16] yaw classes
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

        self.grid_size = _env_int("HISAF_MODEL_GRID_SIZE", 16)
        self.num_cells = self.grid_size * self.grid_size
        self.history_len = 12
        self.goal_dim = 2
        self.bev_flat_dim = self.history_len * self.num_cells
        self.obs_dim_expected = self.bev_flat_dim + self.goal_dim

        self.log_std_parameter = nn.Parameter(
            torch.full(size=(self.num_actions,), fill_value=0.0),
            requires_grad=True,
        )
        self._shared_output = None

    def split_states(self, states: torch.Tensor):
        states = states.float()

        # skrl / Gym wrappers may return either:
        #   [B, obs_dim]
        # or:
        #   [B, 1, obs_dim]
        # or other tensorized shapes.
        # Always preserve batch dim and flatten the remaining observation dims.
        if states.ndim == 1:
            states = states.unsqueeze(0)
        elif states.ndim > 2:
            states = states.reshape(states.shape[0], -1)

        if states.shape[-1] < self.obs_dim_expected:
            raise RuntimeError(
                f"HiSAF model expected obs dim >= {self.obs_dim_expected}, got {states.shape[-1]}, "
                f"full shape={tuple(states.shape)}"
            )

        states = states[:, : self.obs_dim_expected]

        bev_history = states[:, : self.bev_flat_dim].reshape(
            states.shape[0],
            self.history_len,
            self.num_cells,
        )
        goal = states[:, self.bev_flat_dim : self.bev_flat_dim + self.goal_dim]
        return bev_history, goal

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        if role == "value":
            return DeterministicMixin.act(self, inputs, role)
        raise ValueError(f"Unknown role: {role}")

    def compute(self, inputs, role=""):
        if role == "policy":
            states = unflatten_tensorized_space(
                self.observation_space,
                inputs.get("states"),
            )
            z = self.encode(states)
            self._shared_output = z
            output = self.policy_layer(z)
            return output, self.log_std_parameter, {}

        if role == "value":
            if self._shared_output is None:
                states = unflatten_tensorized_space(
                    self.observation_space,
                    inputs.get("states"),
                )
                z = self.encode(states)
            else:
                z = self._shared_output

            self._shared_output = None
            value = self.value_layer(z)
            return value, {}

        raise ValueError(f"Unknown role: {role}")


class MLPFrameEncoder(nn.Module):
    def __init__(self, frame_dim: int = 256, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(frame_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        y = self.net(x.reshape(b * t, c))
        return y.reshape(b, t, -1)
