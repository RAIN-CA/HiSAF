import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase


class HiSAFSpatialTransformerSharedModel(HiSAFSharedModelBase):
    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.d_model = 96
        self.nhead = 4
        self.num_layers = 2
        self.ffn_dim = 192

        xs = torch.linspace(-2.0, 2.0, self.grid_size)
        ys = torch.linspace(-2.0, 2.0, self.grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack(
            [
                xx.reshape(-1) / 2.0,
                yy.reshape(-1) / 2.0,
            ],
            dim=-1,
        )
        self.register_buffer("bev_cell_coords", coords, persistent=False)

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
            nn.Linear(self.d_model, 192),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(192, self.num_actions)
        self.value_layer = nn.Linear(192, 1)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, goal = self.split_states(states)

        bev_temporal = bev_history.transpose(1, 2).contiguous()

        coords = self.bev_cell_coords.to(device=states.device, dtype=states.dtype)
        coords = coords.unsqueeze(0).expand(states.shape[0], -1, -1)

        bev_tokens = torch.cat([bev_temporal, coords], dim=-1)
        bev_tokens = self.bev_token_embed(bev_tokens) + self.bev_type_embed

        goal_token = self.goal_token_embed(goal).unsqueeze(1) + self.goal_type_embed

        tokens = torch.cat([goal_token, bev_tokens], dim=1)
        encoded = self.transformer(tokens)

        return self.post(encoded[:, 0, :])
