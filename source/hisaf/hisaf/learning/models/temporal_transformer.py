import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFTemporalTransformerSharedModel(HiSAFSharedModelBase):
    """
    Temporal Transformer with explicit goal-query decoder cross-attention.

    Observation layout is unchanged:
        BEV history: [B, 12, 16*16], newest-first from env
        goal polar:  [B, 2]

    Architecture:
        1. Encode each BEV frame with MLPFrameEncoder.
        2. Add temporal embedding and pass BEV sequence through TransformerEncoder.
        3. Encode current goal as a decoder query.
        4. Use TransformerDecoder cross-attention:
              query = goal token
              memory = encoded BEV temporal memory
        5. Actor/critic use decoder output + raw goal embedding.

    This keeps the same input/output interface but gives the policy an explicit
    cross-attention mechanism for goal-conditioned temporal obstacle reasoning.
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_embed_dim = 64

        self.d_model = 128
        self.nhead = 4
        self.encoder_layers = 2
        self.decoder_layers = 2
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

        self.bev_input_proj = nn.Sequential(
            nn.Linear(self.frame_embed_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
        )

        self.goal_query_proj = nn.Sequential(
            nn.Linear(self.goal_embed_dim, self.d_model),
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

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.goal_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.decoder_layers,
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

        # BEV temporal memory.
        memory_tokens = self.bev_input_proj(frame_z)
        memory_tokens = memory_tokens + self.time_embed.to(
            device=states.device,
            dtype=memory_tokens.dtype,
        )
        memory = self.temporal_encoder(memory_tokens)

        # Goal token as decoder query. Cross-attention lets the goal query select
        # useful temporal BEV evidence instead of only reading the last token.
        goal_query = self.goal_query_proj(goal_z).unsqueeze(1)
        decoded = self.goal_decoder(tgt=goal_query, memory=memory)
        goal_conditioned_z = decoded[:, 0, :]

        # Residual final goal conditioning.
        z = torch.cat([goal_conditioned_z, goal_z], dim=-1)
        return self.post(z)
