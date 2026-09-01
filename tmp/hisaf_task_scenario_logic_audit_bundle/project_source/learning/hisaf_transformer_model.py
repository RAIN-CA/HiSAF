import torch
import torch.nn as nn

from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.utils.spaces.torch import unflatten_tensorized_space


class HiSAFTransformerSharedModel(GaussianMixin, DeterministicMixin, Model):
    """Shared actor-critic model for HiSAF Temporal-BEV Transformer.

    Observation layout:
        states[:, :1024]     -> 4 x 16 x 16 BEV history, newest-first
        states[:, 1024:1026] -> goal polar features:
                                [distance_norm, heading_error_norm]

    BEV token:
        [occ_t, occ_t-0.2, occ_t-0.4, occ_t-0.6, x_norm, y_norm]

    Policy output:
        16D continuous logits/means
        [0:9] direction classes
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

        self.grid_size = 16
        self.num_cells = self.grid_size * self.grid_size
        self.history_len = 4
        self.goal_dim = 2
        self.bev_flat_dim = self.history_len * self.num_cells

        self.d_model = 64
        self.nhead = 4
        self.num_layers = 2
        self.ffn_dim = 128

        # BEV grid is aligned with environment cfg:
        # radar_bev_x_range = [-1, 5]
        # radar_bev_y_range = [-3, 3]
        xs = torch.linspace(-1.0, 5.0, self.grid_size)
        ys = torch.linspace(-3.0, 3.0, self.grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack(
            [
                xx.reshape(-1) / 5.0,
                yy.reshape(-1) / 3.0,
            ],
            dim=-1,
        )
        self.register_buffer("bev_cell_coords", coords, persistent=False)

        # Per-cell token input = 4 temporal occupancies + x/y coordinates.
        self.bev_token_embed = nn.Sequential(
            nn.Linear(self.history_len + 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
        )

        self.goal_token_embed = nn.Sequential(
            nn.Linear(self.goal_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
        )

        self.goal_type_embed = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.bev_type_embed = nn.Parameter(torch.zeros(1, 1, self.d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
        )

        self.post = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 128),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(128, self.num_actions)
        self.value_layer = nn.Linear(128, 1)

        self.log_std_parameter = nn.Parameter(
            torch.full(size=(self.num_actions,), fill_value=0.0),
            requires_grad=True,
        )

        self._shared_output = None

    def _encode(self, states: torch.Tensor) -> torch.Tensor:
        # states: [B, 1026]
        # bev_history: [B, 4, 256] newest-first
        bev_history = states[:, : self.bev_flat_dim].reshape(
            -1,
            self.history_len,
            self.num_cells,
        )
        goal = states[:, self.bev_flat_dim : self.bev_flat_dim + self.goal_dim]

        # Convert to per-cell temporal token: [B, 256, 4]
        bev_temporal = bev_history.transpose(1, 2).contiguous()

        coords = self.bev_cell_coords.to(device=states.device, dtype=states.dtype)
        coords = coords.unsqueeze(0).expand(states.shape[0], -1, -1)

        # [B, 256, 6] = [occ_t, occ_t-0.2, occ_t-0.4, occ_t-0.6, x, y]
        bev_tokens = torch.cat([bev_temporal, coords], dim=-1)
        bev_tokens = self.bev_token_embed(bev_tokens)
        bev_tokens = bev_tokens + self.bev_type_embed

        goal_token = self.goal_token_embed(goal).unsqueeze(1)
        goal_token = goal_token + self.goal_type_embed

        tokens = torch.cat([goal_token, bev_tokens], dim=1)
        encoded = self.transformer(tokens)

        # Goal token is the decision token.
        z = encoded[:, 0, :]
        return self.post(z)

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        elif role == "value":
            return DeterministicMixin.act(self, inputs, role)
        raise ValueError(f"Unknown role: {role}")

    def compute(self, inputs, role=""):
        if role == "policy":
            states = unflatten_tensorized_space(
                self.observation_space,
                inputs.get("states"),
            )
            z = self._encode(states)
            self._shared_output = z
            output = self.policy_layer(z)
            return output, self.log_std_parameter, {}

        elif role == "value":
            if self._shared_output is None:
                states = unflatten_tensorized_space(
                    self.observation_space,
                    inputs.get("states"),
                )
                z = self._encode(states)
            else:
                z = self._shared_output

            self._shared_output = None
            value = self.value_layer(z)
            return value, {}

        raise ValueError(f"Unknown role: {role}")
