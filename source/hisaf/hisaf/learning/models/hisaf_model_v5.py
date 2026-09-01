"""HiSAF V5 family: prediction-grounded rollout (single file, V4 untouched).

V5 keeps the EXACT V4 parameter tree (93 state-dict keys, cross-loadable with
every V4-family checkpoint) and rewires only the forward path of the rollout
branch:

    frame_logits_k -> sigmoid -> shared frame_encoder -> bev_input_proj
                   -> + future_step_embed_k -> decision token k

so the quantity BEV supervision trains (the predicted occupancy maps) IS the
quantity the policy consumes ("supervise what you eat"). Meant to be trained
with HISAF_BEV_SUP_EGO_DECOUPLE=1, where those maps live in the CURRENT robot
frame and read as pure object-path forecasts.

Env switches:
    HISAF_V5_DETACH_ROLLOUT=1  build decision tokens from pred_occ.detach():
        the policy gradient cannot shape the predictor modules (future_cell /
        future_input_proj / future_frame_head and the rollout seed path); the
        supervision path is untouched because the BEVSup loss consumes
        _last_future_frame_logits directly. Shared encoders (frame_encoder,
        bev_input_proj) still receive policy gradient through the token path.

future_rollout_state_proj stays constructed but is unused in the V5 forward
(documented dead parameters, keeps the 93-key family tree).
NOTE: encode() below is a copy of HiSAFModelV4.encode (source md5 0d2eefb4)
with only the decision-token construction changed -- keep in sync if V4 ever
changes.
"""

import os

import torch

from .hisaf_model_v4 import HiSAFModelV4, HiSAFModelV4NoRoll


class HiSAFModelV5(HiSAFModelV4):
    GROUND_TOKENS_IN_PREDICTIONS = True

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        self._v5_detach = os.environ.get("HISAF_V5_DETACH_ROLLOUT", "0") == "1"
        print(
            "[HiSAF][V5] prediction-grounded rollout active:",
            f"detach_rollout={self._v5_detach}",
            f"has_rollout={self.HAS_ROLLOUT}",
        )

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        bev_history, velocity_history, goal = self.split_states_with_velocity(states)

        bev_seq = torch.flip(bev_history, dims=[1])
        vel_seq = torch.flip(velocity_history, dims=[1])

        frame_z = self.frame_encoder(bev_seq)
        velocity_z = self.velocity_encoder(vel_seq)
        goal_z = self.goal_encoder(goal)

        memory_tokens = self.bev_input_proj(frame_z)
        memory_tokens = memory_tokens + velocity_z
        memory_tokens = memory_tokens + self.time_embed.to(
            device=states.device,
            dtype=memory_tokens.dtype,
        )

        history_out, (h_n, c_n) = self.history_lstm(memory_tokens)
        current_obs_hidden = history_out[:, -1, :]

        goal_query_vec = self.goal_query_proj(goal_z)

        h = h_n[-1]
        c = c_n[-1]

        if self.HAS_ROLLOUT:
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
            pred_logits_seq = torch.stack(future_logits, dim=1)
        else:
            future_hidden = None
            self._future_hiddens_seq = None
            pred_logits_seq = None

        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        if self.HAS_ROLLOUT:
            # V5 change: decision tokens are the RE-ENCODED predicted occupancy
            # maps (through the shared frame encoder + input projection), not
            # projections of the rollout hidden states. What supervision makes
            # accurate is exactly what the policy reads.
            pred_occ = torch.sigmoid(pred_logits_seq)
            token_src = pred_occ.detach() if self._v5_detach else pred_occ
            future_token = self.bev_input_proj(self.frame_encoder(token_src))
            future_token = future_token + self.future_step_embed.to(
                device=states.device,
                dtype=future_token.dtype,
            )
            decision_memory = torch.cat([current_token, future_token], dim=1)
        else:
            decision_memory = current_token

        mem_normed = self.decision_memory_norm(decision_memory)
        decision_hidden = self._readout(mem_normed, goal_query_vec)

        self._last_future_frame_logits = pred_logits_seq
        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden

        z = torch.cat([decision_hidden, goal_z], dim=-1)
        return self.post(z)


# --- self-registration into the HiSAF model registry (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k, _cls in (
    ("hisaf_v5", HiSAFModelV5),
    ("v5", HiSAFModelV5),
    ("v5_full", HiSAFModelV5),
    ("v5_noroll", HiSAFModelV4NoRoll),
):
    _hisaf_registry._MODEL_REGISTRY[_k] = _cls


# V6 piggyback: importing the V5 module also registers the V6 family.
try:  # noqa: SIM105
    from . import hisaf_model_v6  # noqa: F401
except Exception as _v6_exc:  # pragma: no cover
    print(f"[HiSAF][V6] registration skipped: {_v6_exc}")
