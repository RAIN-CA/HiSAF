"""HiSAF V6: oracle-supervised, action-affordance world model rollout.

Changes vs V5 (same 93 key names, DIFFERENT first post-layer shape; NOT
cross-loadable with V4/V5 checkpoints):
  1. rollout_frame_interval_steps: prediction frame spacing in env steps, a
     plain self attribute injected via HISAF_ROLLOUT_INTERVAL_STEPS (default
     10 = 0.2 s at 50 Hz). Not a weight; train/probe read it off the model so
     model and supervision stay locked.
  2. Supervision space fix: _last_future_frame_pred = sigmoid(logits) is the
     quantity the oracle loss trains AND the quantity tokens/risk consume.
  3. R[9,K] affordance risk head: 8 compass directions + stationary. For
     direction d at step k the probe displacement is d_hat * v_probe * k*dt*itv
     (stationary: zero); risk = mean predicted occupancy inside a disc of
     radius HISAF_V6_RISK_RADIUS around that displacement. A ZERO-PARAMETER
     analytic operator (45 dims) concatenated into the post-MLP input.
  4. Token/risk source switch HISAF_V6_TOKEN_SOURCE in {learned|oracle|zero}:
     oracle reads maps some driver placed on self._hisaf_external_maps
     (eval-side hook; observations are preprocessor-normalized so the tail
     cannot be read from states inside the model), zero is the lower bound.

Env switches: HISAF_ROLLOUT_INTERVAL_STEPS, HISAF_V6_TOKEN_SOURCE,
HISAF_V6_PROBE_SPEED (default 1.0 m/s), HISAF_V6_RISK_RADIUS (default 0.45 m,
mirrors cfg.collision_distance), HISAF_BEV_XMIN/XMAX/YMIN/YMAX (window),
HISAF_V5_DETACH_ROLLOUT (still honoured for learned mode).
"""

import os

import torch
import torch.nn as nn

from .hisaf_model_v5 import HiSAFModelV5


class HiSAFModelV6(HiSAFModelV5):

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        self.rollout_frame_interval_steps = int(os.environ.get("HISAF_ROLLOUT_INTERVAL_STEPS", "10"))
        self._v6_token_source = os.environ.get("HISAF_V6_TOKEN_SOURCE", "learned")
        self._v6_probe_vx = float(os.environ.get("HISAF_V6_PROBE_VX", "2.0"))
        self._v6_probe_vy = float(os.environ.get("HISAF_V6_PROBE_VY", "0.8"))
        self._v6_risk_radius = float(os.environ.get("HISAF_V6_RISK_RADIUS", "0.45"))
        self._v6_xmin = float(os.environ.get("HISAF_BEV_XMIN", "-2.0"))
        self._v6_xmax = float(os.environ.get("HISAF_BEV_XMAX", "2.0"))
        self._v6_ymin = float(os.environ.get("HISAF_BEV_YMIN", "-2.0"))
        self._v6_ymax = float(os.environ.get("HISAF_BEV_YMAX", "2.0"))
        self._v6_risk_masks = None
        self._v6_risk_counts = None
        self._v6_oracle_warned = False
        self._last_future_frame_pred = None
        vx = self._v6_probe_vx
        vy = self._v6_probe_vy
        # 9 probes == the robot's 9 discrete (vx, vy) command combos: R[a, k]
        # reads as "collision risk k*interval after committing command a".
        self._v6_probe_vels = torch.tensor(
            [[0.0, 0.0], [vx, 0.0], [vx, vy], [0.0, vy], [-vx, vy],
             [-vx, 0.0], [-vx, -vy], [0.0, -vy], [vx, -vy]],
            dtype=torch.float32,
        )
        self.num_risk_dirs = int(self._v6_probe_vels.shape[0])
        # Rebuild post with the 45-dim risk vector appended to its input.
        risk_dim = self.num_risk_dirs * self.future_steps
        self.post = nn.Sequential(
            nn.LayerNorm(self.d_model + self.goal_embed_dim + risk_dim),
            nn.Linear(self.d_model + self.goal_embed_dim + risk_dim, self.head_hidden_dim),
            nn.ELU(),
            nn.Linear(self.head_hidden_dim, self.head_hidden_dim),
            nn.ELU(),
        )
        print(
            "[HiSAF][V6] oracle-affordance rollout active:",
            f"interval_steps={self.rollout_frame_interval_steps}",
            f"token_source={self._v6_token_source}",
            f"probe_vx={self._v6_probe_vx}",
            f"probe_vy={self._v6_probe_vy}",
            f"risk_radius={self._v6_risk_radius}",
            f"risk_dims={risk_dim}",
        )

    def _v6_build_risk_masks(self, device, dtype):
        n_cells = int(self.num_cells)
        g = int(round(float(n_cells) ** 0.5))
        xs = torch.linspace(self._v6_xmin, self._v6_xmax, g, device=device)
        ys = torch.linspace(self._v6_ymin, self._v6_ymax, g, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cells = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        dt = 0.02
        vels = self._v6_probe_vels.to(device)
        ks = torch.arange(1, self.future_steps + 1, device=device, dtype=torch.float32)
        disp = vels[:, None, :] * (self.rollout_frame_interval_steps * dt) * ks[None, :, None]
        dist = torch.norm(cells[None, None, :, :] - disp[:, :, None, :], dim=-1)
        masks = (dist <= self._v6_risk_radius).to(dtype)
        counts = masks.sum(dim=-1).clamp_min(1.0)
        self._v6_risk_masks = masks
        self._v6_risk_counts = counts

    def _v6_risk(self, pred_occ: torch.Tensor) -> torch.Tensor:
        if (self._v6_risk_masks is None
                or (not self._v6_risk_masks.device == pred_occ.device)
                or (not self._v6_risk_masks.dtype == pred_occ.dtype)):
            self._v6_build_risk_masks(pred_occ.device, pred_occ.dtype)
        r = torch.einsum("bkc,dkc->bdk", pred_occ, self._v6_risk_masks)
        r = r / self._v6_risk_counts[None, :, :]
        return r.reshape(pred_occ.shape[0], -1)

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
            pred_occ = torch.sigmoid(pred_logits_seq)
            self._last_future_frame_pred = pred_occ
            ts = self._v6_token_source
            if ts == "oracle":
                ext = getattr(self, "_hisaf_external_maps", None)
                if ext is None:
                    if not self._v6_oracle_warned:
                        print("[HiSAF][V6] token_source=oracle but _hisaf_external_maps unset; using zeros")
                        self._v6_oracle_warned = True
                    token_src = torch.zeros_like(pred_occ)
                else:
                    token_src = ext.to(device=pred_occ.device, dtype=pred_occ.dtype).detach()
            elif ts == "zero":
                token_src = torch.zeros_like(pred_occ)
            else:
                token_src = pred_occ.detach() if self._v5_detach else pred_occ
            risk = self._v6_risk(token_src)
            future_token = self.bev_input_proj(self.frame_encoder(token_src))
            future_token = future_token + self.future_step_embed.to(
                device=states.device,
                dtype=future_token.dtype,
            )
            decision_memory = torch.cat([current_token, future_token], dim=1)
        else:
            decision_memory = current_token
            risk = torch.zeros(
                states.shape[0],
                self.num_risk_dirs * self.future_steps,
                device=states.device,
                dtype=current_token.dtype,
            )

        mem_normed = self.decision_memory_norm(decision_memory)
        decision_hidden = self._readout(mem_normed, goal_query_vec)

        self._last_future_frame_logits = pred_logits_seq
        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden
        self._last_risk_vector = risk

        z = torch.cat([decision_hidden, goal_z, risk], dim=-1)
        return self.post(z)


# --- self-registration (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k, _cls in (
    ("hisaf_v6", HiSAFModelV6),
    ("v6", HiSAFModelV6),
    ("v6_full", HiSAFModelV6),
):
    _hisaf_registry._MODEL_REGISTRY[_k] = _cls


# V6.1 piggyback: importing the V6 module also registers the V6.1 family.
try:  # noqa: SIM105
    from . import hisaf_model_v61  # noqa: F401
except Exception as _v61_exc:  # pragma: no cover
    print(f"[HiSAF][V6.1] registration skipped: {_v61_exc}")
