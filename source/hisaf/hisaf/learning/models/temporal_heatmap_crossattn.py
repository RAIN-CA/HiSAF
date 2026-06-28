import math

import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFTemporalHeatmapCrossAttnSharedModel(HiSAFSharedModelBase):
    """
    Temporal BEV encoder + goal-heatmap query cross-attention.

    Observation layout is unchanged:
        BEV history: [B, 12, 16*16], newest-first from env
        goal polar:  [B, 2]

    Key idea:
        The scalar goal polar input is internally converted into a spatial
        16x16 goal heatmap aligned with the BEV grid. This goal heatmap is
        encoded as a query token and cross-attends the temporal BEV memory.

    Architecture:
        1. BEV history:
             [B, T, 256] -> frame_encoder -> [B, T, 128]
             -> TransformerEncoder -> BEV memory [B, T, 128]

        2. Goal polar:
             [B, 2] -> differentiable goal heatmap [B, 256]
             -> goal_heatmap_encoder -> goal query [B, 1, 128]

        3. Cross attention:
             query = goal heatmap token
             key/value = temporal BEV memory

        4. Policy/value:
             concat(cross_attn_output, goal_heatmap_feature, goal_polar_feature)
             -> actor / critic
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_heatmap_embed_dim = 128
        self.goal_polar_embed_dim = 32
        self.d_model = 128
        self.nhead = 4
        self.encoder_layers = 2
        self.decoder_layers = 1
        self.ffn_dim = 256
        self.head_hidden_dim = 192

        # Keep the grid aligned with the current BEV config:
        # x/y local range is [-2, 2] and grid is 16x16.
        self.heatmap_sigma = 0.35
        self.heatmap_project_radius = 1.80
        self.goal_distance_norm = 8.0

        self.frame_encoder = MLPFrameEncoder(
            frame_dim=self.num_cells,
            hidden_dim=128,
            out_dim=self.frame_embed_dim,
        )

        self.bev_input_proj = nn.Sequential(
            nn.Linear(self.frame_embed_dim, self.d_model),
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
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.encoder_layers,
        )

        self.goal_heatmap_encoder = nn.Sequential(
            nn.Linear(self.num_cells, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, self.goal_heatmap_embed_dim),
            nn.LayerNorm(self.goal_heatmap_embed_dim),
            nn.ELU(),
        )

        self.goal_polar_encoder = nn.Sequential(
            nn.Linear(self.goal_dim, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, self.goal_polar_embed_dim),
            nn.ELU(),
        )

        self.goal_query_proj = nn.Sequential(
            nn.Linear(self.goal_heatmap_embed_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.goal_cross_attn_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.decoder_layers,
        )

        fused_dim = self.d_model + self.goal_heatmap_embed_dim + self.goal_polar_embed_dim
        self.post = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, self.head_hidden_dim),
            nn.ELU(),
            nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(self.head_hidden_dim, self.num_actions)
        self.value_layer = nn.Linear(self.head_hidden_dim, 1)

        # Grid buffers are created in normalized local BEV coordinates.
        xs = torch.linspace(-2.0, 2.0, self.grid_size)
        ys = torch.linspace(-2.0, 2.0, self.grid_size)
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
        self.register_buffer("goal_grid_x", grid_x.reshape(1, -1), persistent=False)
        self.register_buffer("goal_grid_y", grid_y.reshape(1, -1), persistent=False)

    def _goal_polar_to_heatmap(self, goal: torch.Tensor) -> torch.Tensor:
        """Convert goal polar [distance, angle] into a 16x16 BEV-aligned heatmap."""
        goal_dist = goal[:, 0].clamp_min(0.0)
        goal_angle = goal[:, 1]

        # Project far-away target to the local BEV boundary along its direction.
        # This keeps the heatmap informative even when the true target is 8m away
        # while BEV only spans about 4m.
        radius = torch.clamp(goal_dist, min=0.0, max=float(self.heatmap_project_radius))
        far_mask = goal_dist > float(self.heatmap_project_radius)
        radius = torch.where(
            far_mask,
            torch.full_like(radius, float(self.heatmap_project_radius)),
            radius,
        )

        goal_x = radius * torch.cos(goal_angle)
        goal_y = radius * torch.sin(goal_angle)

        dx = self.goal_grid_x.to(device=goal.device, dtype=goal.dtype) - goal_x.unsqueeze(-1)
        dy = self.goal_grid_y.to(device=goal.device, dtype=goal.dtype) - goal_y.unsqueeze(-1)

        sigma2 = float(self.heatmap_sigma) ** 2
        heatmap = torch.exp(-0.5 * (dx * dx + dy * dy) / max(sigma2, 1.0e-6))

        # Add a mild distance scale so near-goal and far-goal states remain separable.
        # Keep a nonzero floor so the directional cue never disappears.
        distance_scale = torch.clamp(goal_dist / float(self.goal_distance_norm), 0.0, 1.0)
        heatmap = heatmap * (0.5 + 0.5 * distance_scale.unsqueeze(-1))

        return heatmap

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, goal = self.split_states(states)

        # Env stores newest-first. Temporal encoder reads oldest -> newest.
        bev_seq = torch.flip(bev_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        bev_tokens = self.bev_input_proj(frame_z)
        bev_tokens = bev_tokens + self.time_embed.to(
            device=states.device,
            dtype=bev_tokens.dtype,
        )

        bev_memory = self.temporal_encoder(bev_tokens)

        goal_heatmap = self._goal_polar_to_heatmap(goal)
        goal_heatmap_z = self.goal_heatmap_encoder(goal_heatmap)
        goal_polar_z = self.goal_polar_encoder(goal)

        goal_query = self.goal_query_proj(goal_heatmap_z).unsqueeze(1)

        # Goal heatmap query cross-attends temporal obstacle memory.
        decoded = self.goal_cross_attn_decoder(
            tgt=goal_query,
            memory=bev_memory,
        )
        goal_conditioned_z = decoded[:, 0, :]

        z = torch.cat([goal_conditioned_z, goal_heatmap_z, goal_polar_z], dim=-1)
        return self.post(z)
