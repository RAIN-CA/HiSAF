import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFTemporalLSTMSharedModel(HiSAFSharedModelBase):
    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_embed_dim = 64
        self.temporal_input_dim = self.frame_embed_dim + self.goal_embed_dim
        self.rnn_hidden_dim = 128
        self.rnn_layers = 1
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

        self.temporal = nn.LSTM(
            input_size=self.temporal_input_dim,
            hidden_size=self.rnn_hidden_dim,
            num_layers=self.rnn_layers,
            batch_first=True,
        )

        self.post = nn.Sequential(
            nn.LayerNorm(self.rnn_hidden_dim + self.goal_embed_dim),
            nn.Linear(self.rnn_hidden_dim + self.goal_embed_dim, self.head_hidden_dim),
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

        out, _ = self.temporal(temporal_input)
        temporal_z = out[:, -1, :]

        # Residual final goal conditioning for actor-critic decision.
        z = torch.cat([temporal_z, goal_z], dim=-1)
        return self.post(z)
