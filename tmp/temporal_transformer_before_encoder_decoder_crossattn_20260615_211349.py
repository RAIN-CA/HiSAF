import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFTemporalTransformerSharedModel(HiSAFSharedModelBase):
    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_embed_dim = 64
        self.temporal_input_dim = self.frame_embed_dim + self.goal_embed_dim

        self.d_model = 128
        self.nhead = 4
        self.num_layers = 2
        self.ffn_dim = 256
        self.head_hidden_dim = 192

        self.frame_encoder = MLPFrameEncoder(
            frame_dim=self.num_cells,
            hidden_dim=128,
            out_dim=self.frame_embed_dim,
        )

        self.goal_encoder = nn.Sequential(
            nn.Linear(self.goal_dim, self.goal_embed_dim),
            nn.LayerNorm(self.goal_embed_dim),
            nn.ELU(),
            nn.Linear(self.goal_embed_dim, self.goal_embed_dim),
            nn.ELU(),
        )

        self.temporal_input_proj = nn.Sequential(
            nn.Linear(self.temporal_input_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
        )

        self.time_embed = nn.Parameter(torch.zeros(1, self.history_len, self.d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
        )

        self.post = nn.Sequential(
            nn.LayerNorm(self.d_model + self.goal_embed_dim),
            nn.Linear(self.d_model + self.goal_embed_dim, self.head_hidden_dim),
            nn.ELU(),
            nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(self.head_hidden_dim, self.num_actions)
        self.value_layer = nn.Linear(self.head_hidden_dim, 1)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, goal = self.split_states(states)

        # Env stores newest-first. Temporal encoder reads oldest -> newest.
        bev_seq = torch.flip(bev_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        goal_z = self.goal_encoder(goal)

        # Goal-conditioned temporal sequence:
        # repeat the current goal embedding at every historical frame.
        goal_seq = goal_z.unsqueeze(1).expand(-1, self.history_len, -1)
        temporal_input = torch.cat([frame_z, goal_seq], dim=-1)

        temporal_tokens = self.temporal_input_proj(temporal_input)
        temporal_tokens = temporal_tokens + self.time_embed.to(device=states.device, dtype=states.dtype)

        encoded = self.temporal(temporal_tokens)
        temporal_z = encoded[:, -1, :]

        # Residual final goal conditioning for actor-critic decision.
        z = torch.cat([temporal_z, goal_z], dim=-1)
        return self.post(z)
