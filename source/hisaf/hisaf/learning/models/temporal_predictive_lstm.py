import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFPredictiveLSTMSharedModel(HiSAFSharedModelBase):
    """
    Predictive LSTM variant for HiSAF.

    Purpose:
        Fast alternative to temporal_predictive_transformer.

    Observation layout:
        BEV history: [B, 12, 16*16], newest-first from env
        goal polar:  [B, 2]

    Design:
        1. Encode historical BEV frames.
        2. Use LSTM over observed history to get current_obs_hidden.
        3. Use LSTMCell for 5-step latent future self-rollout.
        4. Keep the same dual-state decision idea:
              current real hidden + final future hidden
        5. Keep the final goal-conditioned cross-attention decision decoder.
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.frame_embed_dim = 128
        self.goal_embed_dim = 64
        self.d_model = 128
        self.nhead = 4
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

        # LSTM replaces the transformer temporal encoder.
        self.history_lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
        )

        # LSTMCell replaces the transformer autoregressive future decoder.
        self.future_input_proj = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.future_cell = nn.LSTMCell(
            input_size=self.d_model,
            hidden_size=self.d_model,
        )

        # Optional future BEV head, kept for compatibility/debug.
        self.future_frame_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.num_cells),
        )

        # Same dual-state processing as predictive transformer.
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

        # Keep the final cross-attention decoder.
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
            num_layers=1,
        )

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

        # Env stores newest-first. LSTM reads oldest -> newest.
        bev_seq = torch.flip(bev_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        goal_z = self.goal_encoder(goal)

        memory_tokens = self.bev_input_proj(frame_z)
        memory_tokens = memory_tokens + self.time_embed.to(
            device=states.device,
            dtype=memory_tokens.dtype,
        )

        history_out, (h_n, c_n) = self.history_lstm(memory_tokens)
        current_obs_hidden = history_out[:, -1, :]

        goal_query_vec = self.goal_query_proj(goal_z)

        # Future self-rollout in latent space.
        h = h_n[-1]
        c = c_n[-1]

        future_logits = []
        for step in range(self.future_steps):
            step_embed = self.future_step_embed[:, step, :].to(
                device=states.device,
                dtype=h.dtype,
            )
            step_embed = step_embed.expand(h.shape[0], -1)

            future_input = torch.cat([h, goal_query_vec, step_embed], dim=-1)
            future_input = self.future_input_proj(future_input)

            h, c = self.future_cell(future_input, (h, c))

            frame_logits = self.future_frame_head(h)
            future_logits.append(frame_logits)

        future_hidden = h

        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        future_token = self.future_rollout_state_proj(future_hidden).unsqueeze(1)
        decision_memory = torch.cat([current_token, future_token], dim=1)

        goal_query = goal_query_vec.unsqueeze(1)
        decision_decoded = self.decision_decoder(
            tgt=goal_query,
            memory=self.decision_memory_norm(decision_memory),
        )
        decision_hidden = decision_decoded[:, 0, :]

        self._last_future_frame_logits = torch.stack(future_logits, dim=1)
        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden

        z = torch.cat([decision_hidden, goal_z], dim=-1)
        return self.post(z)
