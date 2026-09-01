import os
import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


class HiSAFPredictiveLSTMVelTokenGoalFreeModel(HiSAFSharedModelBase):
    """
    Predictive LSTM variant with per-frame robot velocity token.

    Use with:
        TASK=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0
        MODEL_TYPE=temporal_predictive_lstm_vel_token

    Observation layout:
        BEV history:
            states[:, :3072] -> [B, 12, 16*16], newest-first from env
        velocity history:
            states[:, 3072:3108] -> [B, 12, 3], newest-first from env
            [vx_body_norm, vy_body_norm, wz_body_norm]
        goal polar:
            states[:, 3108:3110] -> [B, 2]

    Design:
        Same as temporal_predictive_lstm, except that each historical BEV token
        is conditioned by the same-time robot velocity token:

            memory_token_i = BEV_token_i + velocity_token_i + time_embedding_i

        Then the original architecture is preserved:
            history LSTM -> current_obs_hidden
            future LSTMCell self-rollout -> future_hidden
            [current_obs_hidden, future_hidden] -> TransformerDecoder cross-attn
            goal-conditioned policy/value head
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.velocity_dim = 3
        self.velocity_flat_dim = self.history_len * self.velocity_dim
        self.obs_dim_expected = self.bev_flat_dim + self.velocity_flat_dim + self.goal_dim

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

        self.velocity_encoder = nn.Sequential(
            nn.Linear(self.velocity_dim, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ELU(),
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

        self.history_lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
        )

        self.future_input_proj = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.future_cell = nn.LSTMCell(
            input_size=self.d_model,
            hidden_size=self.d_model,
        )

        self.future_frame_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.ffn_dim),
            nn.GELU(),
            nn.Linear(self.ffn_dim, self.num_cells),
        )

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

        self._rollout_multitoken = os.environ.get("HISAF_MODEL_ROLLOUT_MULTITOKEN", "0") == "1"
        self._use_goal_attn = os.environ.get("HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER", "1") != "0"
        if not self._use_goal_attn:
            print("[HiSAF][GoalFree] goal cross-attn decoder DISABLED (ablation): decoder query = memory mean")
        self._future_hiddens_seq = None
        self._last_future_frame_logits = None
        self._last_current_obs_hidden = None
        self._last_future_hidden = None
        self._last_decision_hidden = None

        print(
            "[HiSAF][PredictiveLSTM+VelToken+GoalFree] Model initialized:",
            f"obs_dim_expected={self.obs_dim_expected}",
            f"history_len={self.history_len}",
            f"num_cells={self.num_cells}",
            f"velocity_dim={self.velocity_dim}",
            f"d_model={self.d_model}",
        )

    def split_states_with_velocity(self, states: torch.Tensor):
        states = states.float()

        if states.ndim == 1:
            states = states.unsqueeze(0)
        elif states.ndim > 2:
            states = states.reshape(states.shape[0], -1)

        if states.shape[-1] < self.obs_dim_expected:
            raise RuntimeError(
                f"HiSAF PredictiveLSTM+VelToken expected obs dim >= {self.obs_dim_expected}, "
                f"got {states.shape[-1]}, full shape={tuple(states.shape)}"
            )

        states = states[:, : self.obs_dim_expected]

        bev_history = states[:, : self.bev_flat_dim].reshape(
            states.shape[0],
            self.history_len,
            self.num_cells,
        )

        vel_start = self.bev_flat_dim
        vel_end = vel_start + self.velocity_flat_dim
        velocity_history = states[:, vel_start:vel_end].reshape(
            states.shape[0],
            self.history_len,
            self.velocity_dim,
        )

        goal = states[:, vel_end : vel_end + self.goal_dim]
        return bev_history, velocity_history, goal

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, velocity_history, goal = self.split_states_with_velocity(states)

        # Env stores newest-first. Predictive LSTM reads oldest -> newest.
        bev_seq = torch.flip(bev_history, dims=[1])
        vel_seq = torch.flip(velocity_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        velocity_z = self.velocity_encoder(vel_seq)
        goal_z = self.goal_encoder(goal)

        # Original predictive_lstm:
        #   memory_tokens = bev_input_proj(frame_z) + time_embed
        #
        # Velocity-token version:
        #   memory_tokens = bev_input_proj(frame_z) + velocity_token + time_embed
        memory_tokens = self.bev_input_proj(frame_z)
        memory_tokens = memory_tokens + velocity_z
        memory_tokens = memory_tokens + self.time_embed.to(
            device=states.device,
            dtype=memory_tokens.dtype,
        )

        history_out, (h_n, c_n) = self.history_lstm(memory_tokens)
        current_obs_hidden = history_out[:, -1, :]

        goal_query_vec = self.goal_query_proj(goal_z)

        # Future self-rollout in latent space. Kept identical to temporal_predictive_lstm.
        h = h_n[-1]
        c = c_n[-1]

        future_logits = []
        future_hiddens = []
        for step in range(self.future_steps):
            step_embed = self.future_step_embed[:, step, :].to(
                device=states.device,
                dtype=h.dtype,
            )
            step_embed = step_embed.expand(h.shape[0], -1)

            future_input = torch.cat([h, step_embed], dim=-1)
            future_input = self.future_input_proj(future_input)

            h, c = self.future_cell(future_input, (h, c))

            frame_logits = self.future_frame_head(h)
            future_logits.append(frame_logits)
            future_hiddens.append(h)

        future_hidden = h
        self._future_hiddens_seq = torch.stack(future_hiddens, dim=1)

        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        if self._rollout_multitoken and self._future_hiddens_seq is not None:
            # Expose every rollout horizon as its own decision token so the
            # goal-query decoder can attend to transient mid-horizon risk
            # instead of only the compressed final state.
            future_token = self.future_rollout_state_proj(self._future_hiddens_seq)
        else:
            future_token = self.future_rollout_state_proj(future_hidden).unsqueeze(1)
        decision_memory = torch.cat([current_token, future_token], dim=1)

        mem_normed = self.decision_memory_norm(decision_memory)
        if self._use_goal_attn:
            decoder_query = goal_query_vec.unsqueeze(1)
        else:
            # Ablation: goal-agnostic state-summary query (mirrors the
            # configurable model); goal still reaches policy via goal_z concat.
            decoder_query = mem_normed.mean(dim=1, keepdim=True)
        decision_decoded = self.decision_decoder(
            tgt=decoder_query,
            memory=mem_normed,
        )
        decision_hidden = decision_decoded[:, 0, :]

        self._last_future_frame_logits = torch.stack(future_logits, dim=1)
        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden

        z = torch.cat([decision_hidden, goal_z], dim=-1)
        return self.post(z)


# --- self-registration into the HiSAF model registry (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k in (
    "temporal_predictive_lstm_vel_token_goalfree",
    "veltoken_goalfree",
    "goalfree",
):
    _hisaf_registry._MODEL_REGISTRY[_k] = HiSAFPredictiveLSTMVelTokenGoalFreeModel


# V4 family piggyback: any shim that imports this legacy module also gets the
# paper-canonical V4 classes registered (kept protected so partial checkouts
# do not break legacy paths).
try:  # noqa: SIM105
    from . import hisaf_model_v4  # noqa: F401
except Exception as _v4_exc:  # pragma: no cover
    print(f"[HiSAF][V4] registration skipped: {_v4_exc}")
