import os

import torch
import torch.nn as nn

from .base import HiSAFSharedModelBase, MLPFrameEncoder


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return int(default)
    return int(value)


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return str(default)
    return str(value).strip()


class HiSAFConfigurablePredictiveLSTMSharedModel(HiSAFSharedModelBase):
    """
    Configurable predictive LSTM model for ablation experiments.

    The final published/best model is kept separately in:
        temporal_predictive_lstm_vel_token.py

    This class is for controlled ablations. Its default configuration is intended
    to match the final velocity-token architecture.

    Runtime config is read from environment variables, normally generated from
    configs/experiments/*.yaml through scripts/hisaf/export_experiment_config.py.
    """

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)

        self.history_len = _env_int("HISAF_MODEL_HISTORY_LEN", self.history_len)
        self.future_steps = _env_int("HISAF_MODEL_FUTURE_STEPS", 5)

        self.use_velocity_token = _env_bool("HISAF_MODEL_USE_VELOCITY_TOKEN", True)
        self.use_time_embedding = _env_bool("HISAF_MODEL_USE_TIME_EMBEDDING", True)
        self.use_future_rollout = _env_bool("HISAF_MODEL_USE_FUTURE_ROLLOUT", True)
        self.use_transformer_decoder = _env_bool("HISAF_MODEL_USE_TRANSFORMER_DECODER", True)
        self.use_goal_cross_attn_decoder = _env_bool("HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER", True)
        self.velocity_fusion = _env_str("HISAF_MODEL_VELOCITY_FUSION", "add").lower()

        if self.velocity_fusion not in {"add", "none"}:
            raise ValueError(
                "HISAF_MODEL_VELOCITY_FUSION currently supports only 'add' or 'none', "
                f"got {self.velocity_fusion!r}"
            )

        self.grid_size = _env_int("HISAF_MODEL_GRID_SIZE", 16)
        self.num_cells = self.grid_size * self.grid_size
        self.goal_dim = 2
        self.bev_flat_dim = self.history_len * self.num_cells

        self.velocity_dim = _env_int("HISAF_MODEL_VELOCITY_DIM", 3)
        self.velocity_flat_dim = self.history_len * self.velocity_dim
        self.obs_dim_expected = self.bev_flat_dim + self.velocity_flat_dim + self.goal_dim

        self.frame_embed_dim = _env_int("HISAF_MODEL_FRAME_EMBED_DIM", 128)
        self.goal_embed_dim = _env_int("HISAF_MODEL_GOAL_EMBED_DIM", 64)
        self.d_model = _env_int("HISAF_MODEL_D_MODEL", 128)
        self.nhead = _env_int("HISAF_MODEL_NHEAD", 4)
        self.ffn_dim = _env_int("HISAF_MODEL_FFN_DIM", 256)
        self.head_hidden_dim = _env_int("HISAF_MODEL_HEAD_HIDDEN_DIM", 192)

        if self.future_steps < 0:
            raise ValueError(f"HISAF_MODEL_FUTURE_STEPS must be >= 0, got {self.future_steps}")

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
        self.future_step_embed = nn.Parameter(torch.zeros(1, max(self.future_steps, 1), self.d_model))

        self.history_lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=1,
            batch_first=True,
        )

        self.future_input_proj = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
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

        self._last_future_frame_logits = None
        self._last_current_obs_hidden = None
        self._last_future_hidden = None
        self._last_decision_hidden = None

        print(
            "[HiSAF][ConfigurablePredictiveLSTM] Model initialized:",
            f"obs_dim_expected={self.obs_dim_expected}",
            f"history_len={self.history_len}",
            f"future_steps={self.future_steps}",
            f"use_velocity_token={self.use_velocity_token}",
            f"velocity_fusion={self.velocity_fusion}",
            f"use_time_embedding={self.use_time_embedding}",
            f"use_future_rollout={self.use_future_rollout}",
            f"use_transformer_decoder={self.use_transformer_decoder}",
            f"use_goal_cross_attn_decoder={self.use_goal_cross_attn_decoder}",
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
                f"HiSAF configurable model expected obs dim >= {self.obs_dim_expected}, "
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

        bev_seq = torch.flip(bev_history, dims=[1])
        vel_seq = torch.flip(velocity_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        goal_z = self.goal_encoder(goal)

        memory_tokens = self.bev_input_proj(frame_z)

        if self.use_velocity_token and self.velocity_fusion == "add":
            velocity_z = self.velocity_encoder(vel_seq)
            memory_tokens = memory_tokens + velocity_z

        if self.use_time_embedding:
            memory_tokens = memory_tokens + self.time_embed.to(
                device=states.device,
                dtype=memory_tokens.dtype,
            )

        history_out, (h_n, c_n) = self.history_lstm(memory_tokens)
        current_obs_hidden = history_out[:, -1, :]

        goal_query_vec = self.goal_query_proj(goal_z)

        h = h_n[-1]
        c = c_n[-1]

        future_logits = []

        if self.use_future_rollout and self.future_steps > 0:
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
            self._last_future_frame_logits = torch.stack(future_logits, dim=1)
        else:
            future_hidden = current_obs_hidden
            self._last_future_frame_logits = None

        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        future_token = self.future_rollout_state_proj(future_hidden).unsqueeze(1)
        decision_memory = torch.cat([current_token, future_token], dim=1)
        decision_memory = self.decision_memory_norm(decision_memory)

        if self.use_transformer_decoder:
            if self.use_goal_cross_attn_decoder:
                # Full HiSAF: use the goal embedding as the decoder query.
                # This lets the waypoint actively select between current
                # observation evidence and future-risk evidence.
                decoder_query = goal_query_vec.unsqueeze(1)
            else:
                # Ablation: replace the goal-conditioned query with a
                # goal-agnostic state-summary query. Goal information is
                # still provided to the final policy/value head through
                # goal_z, isolating the value of goal-as-query decoding.
                decoder_query = decision_memory.mean(dim=1, keepdim=True)

            decision_decoded = self.decision_decoder(
                tgt=decoder_query,
                memory=decision_memory,
            )
            decision_hidden = decision_decoded[:, 0, :]
        else:
            decision_hidden = decision_memory.mean(dim=1)

        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden

        z = torch.cat([decision_hidden, goal_z], dim=-1)
        return self.post(z)
