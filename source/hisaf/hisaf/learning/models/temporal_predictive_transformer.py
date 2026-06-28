import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFPredictiveTransformerSharedModel(HiSAFSharedModelBase):
    """
    Predictive temporal Transformer for HiSAF.

    Observation layout:
        BEV history: [B, 12, 16*16], newest-first from env
        goal polar:  [B, 2]

    Current design:
        1. Encode historical BEV frames with TransformerEncoder.
        2. Take the encoded current observation token from the newest frame.
        3. Run 5-step autoregressive future BEV rollout.
        4. Process current_obs_hidden and future_hidden separately.
        5. Use a goal-conditioned cross-attention decoder over both states.
        6. Use the decoded decision hidden for policy/value.

    This keeps both:
        - current real observation representation
        - predicted future representation

    and avoids making the policy depend only on the final imagined hidden state.
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_embed_dim = 64
        self.d_model = 128
        self.nhead = 4
        self.encoder_layers = 2
        self.decoder_layers = 2
        self.future_decoder_layers = 1
        self.decision_decoder_layers = 1
        self.future_steps = 5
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
        self.future_step_embed = nn.Parameter(torch.zeros(1, self.future_steps, self.d_model))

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

        goal_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.goal_decoder = nn.TransformerDecoder(
            goal_decoder_layer,
            num_layers=self.decoder_layers,
        )

        future_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.future_decoder = nn.TransformerDecoder(
            future_decoder_layer,
            num_layers=self.future_decoder_layers,
        )

        # Final decision cross-attention decoder.
        # Query: goal-conditioned query.
        # Memory: [processed current observation hidden, processed final future hidden].
        decision_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decision_decoder = nn.TransformerDecoder(
            decision_decoder_layer,
            num_layers=self.decision_decoder_layers,
        )

        # Predict next BEV occupancy logits from future hidden state.
        self.future_frame_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.num_cells),
        )

        # Re-encode predicted future BEV frame and feed it back to temporal memory.
        self.predicted_frame_encoder = MLPFrameEncoder(
            frame_dim=self.num_cells,
            hidden_dim=128,
            out_dim=self.frame_embed_dim,
        )

        # Separate processing for current observation and rollout future.
        self.current_obs_state_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.future_rollout_state_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.rollout_query_norm = nn.LayerNorm(self.d_model)
        self.rollout_memory_norm = nn.LayerNorm(self.d_model)
        self.decision_memory_norm = nn.LayerNorm(self.d_model)

        self.post = nn.Sequential(
            nn.LayerNorm(self.d_model + self.goal_embed_dim),
            nn.Linear(self.d_model + self.goal_embed_dim, self.head_hidden_dim),
            nn.ELU(),
            nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
            nn.ELU(),
        )

        self.policy_layer = nn.Linear(self.head_hidden_dim, self.num_actions)
        self.value_layer = nn.Linear(self.head_hidden_dim, 1)

        self._last_future_frame_logits = None
        self._last_current_obs_hidden = None
        self._last_future_hidden = None
        self._last_decision_hidden = None

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, goal = self.split_states(states)

        # Env stores newest-first. Temporal encoder reads oldest -> newest.
        bev_seq = torch.flip(bev_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        goal_z = self.goal_encoder(goal)

        memory_tokens = self.bev_input_proj(frame_z)
        memory_tokens = memory_tokens + self.time_embed.to(
            device=states.device,
            dtype=memory_tokens.dtype,
        )
        memory = self.temporal_encoder(memory_tokens)

        # Since bev_seq is oldest -> newest, the last token is the current-frame hidden state.
        current_obs_hidden = memory[:, -1, :]

        goal_query = self.goal_query_proj(goal_z).unsqueeze(1)

        # h0: goal-conditioned latent over observed history.
        decoded = self.goal_decoder(tgt=goal_query, memory=memory)
        hidden = decoded[:, 0, :]

        future_logits = []
        rollout_memory = memory

        # Autoregressive 5-step latent future rollout.
        for step in range(self.future_steps):
            step_embed = self.future_step_embed[:, step : step + 1, :].to(
                device=states.device,
                dtype=memory.dtype,
            )

            rollout_query = hidden.unsqueeze(1) + goal_query + step_embed
            rollout_query = self.rollout_query_norm(rollout_query)

            future_decoded = self.future_decoder(
                tgt=rollout_query,
                memory=self.rollout_memory_norm(rollout_memory),
            )
            hidden = future_decoded[:, 0, :]

            frame_logits = self.future_frame_head(hidden)
            future_logits.append(frame_logits)

            # Feed predicted future BEV back as the newest memory token.
            predicted_frame = torch.sigmoid(frame_logits).unsqueeze(1)
            predicted_frame_z = self.predicted_frame_encoder(predicted_frame)
            predicted_token = self.bev_input_proj(predicted_frame_z)

            rollout_memory = torch.cat(
                [rollout_memory[:, 1:, :], predicted_token],
                dim=1,
            )

        future_hidden = hidden

        # Dual-state decision memory:
        # token 0 = current real observation state
        # token 1 = final imagined future state after 5-step rollout
        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        future_token = self.future_rollout_state_proj(future_hidden).unsqueeze(1)
        decision_memory = torch.cat([current_token, future_token], dim=1)

        decision_decoded = self.decision_decoder(
            tgt=goal_query,
            memory=self.decision_memory_norm(decision_memory),
        )
        decision_hidden = decision_decoded[:, 0, :]

        if future_logits:
            self._last_future_frame_logits = torch.stack(future_logits, dim=1)
        else:
            self._last_future_frame_logits = None

        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden

        z = torch.cat([decision_hidden, goal_z], dim=-1)
        return self.post(z)
