"""HiSAF V6.1: predict-by-advection rollout decoder.

Replaces V6's per-step MLP frame renderer with a structural advection head:
each rollout hidden h_k emits (i) a coarse CUMULATIVE flow field d_k
(flow_grid x flow_grid x 2, metres, displacement from t to t+k*interval) and
(ii) a visibility gate alpha_k; the k-th prediction is synthesised as

    pred_k = sigmoid(alpha_k) * grid_sample(C_t, id - d_k)

so predicted occupancy can only MOVE (or fade via alpha), never repaint in
place - motion is guaranteed by structure, the static-fade basin of the MLP
head is removed. Out-of-window transport vanishes through zeros padding;
entering obstacles cannot be synthesised from C_t (irreducible loss floor,
documented; candidate v6.2 additive residual channel).

Weights: flow head zero-initialised, alpha bias +4 => the model STARTS as
exact persistence (pred ~= C) and can only improve by moving mass.

Key tree: V6's 93 keys + 4 (flow/alpha heads); future_frame_head kept but
unused (superset). NOT cross-loadable with V4/V5/V6 checkpoints.

Probe note: _last_future_frame_pred and _last_future_frame_logits both hold
the SAME [0,1] synthesis - run probes with HISAF_PROBE_APPLY_SIGMOID=0 and
render without --sigmoid.

Env switches (new): HISAF_V61_FLOW_GRID (default 8), HISAF_V61_MAX_DISP
(metres, default 2.5). All V6 switches still apply.
"""

import os

import torch
import torch.nn as nn

from .hisaf_model_v6 import HiSAFModelV6


class HiSAFModelV61(HiSAFModelV6):

    def __init__(self, observation_space, action_space, device):
        super().__init__(observation_space, action_space, device)
        self.v61_flow_grid = int(os.environ.get("HISAF_V61_FLOW_GRID", "8"))
        self._v61_max_disp = float(os.environ.get("HISAF_V61_MAX_DISP", "2.5"))
        self._v61_base_grid = None
        self._v61_scale = None
        self._last_flow_fields = None
        self._last_alpha_maps = None
        # Debug/probe surfaces. Default ON so every eval, probe and figure-shoot
        # path keeps working untouched; TRAINING sets HISAF_V61_EXPOSE=0 to stop
        # retaining these (alpha maps alone are B*K*G*G floats). NOTE the two
        # future_frame attributes are NOT gated: train_bevsup.py backprops the
        # oracle loss through them, so detaching or dropping them would silently
        # kill the prediction branch.
        self._v61_expose = not os.environ.get("HISAF_V61_EXPOSE", "1") == "0"
        g = self.v61_flow_grid
        self.future_flow_head = nn.Linear(self.d_model, g * g * 2)
        nn.init.zeros_(self.future_flow_head.weight)
        nn.init.zeros_(self.future_flow_head.bias)
        self.future_alpha_head = nn.Linear(self.d_model, g * g)
        nn.init.zeros_(self.future_alpha_head.weight)
        nn.init.constant_(self.future_alpha_head.bias, 4.0)
        print(
            "[HiSAF][V6.1] advection decoder active:",
            f"flow_grid={g}",
            f"max_disp={self._v61_max_disp}",
            "(persistence-init: zero flow, alpha~0.98)",
        )

    def _v61_advect(self, cur_flat, flow_m, alpha_logits):
        """pred_k = sigmoid(alpha_k) * grid_sample(C, id - flow_k); flow in metres, frame_t."""
        B = int(cur_flat.shape[0])
        n_cells = int(cur_flat.shape[-1])
        G = int(round(float(n_cells) ** 0.5))
        K = int(flow_m.shape[1])
        base = self._v61_base_grid
        if (base is None
                or (not base.device == cur_flat.device)
                or (not int(base.shape[0]) == G)
                or (not base.dtype == flow_m.dtype)):
            # A6: build the cached base grid in the flow dtype so AMP does not
            # trigger a silent per-call conversion.
            xs = torch.linspace(-1.0, 1.0, G, device=cur_flat.device, dtype=flow_m.dtype)
            gy, gx = torch.meshgrid(xs, xs, indexing="ij")
            self._v61_base_grid = torch.stack([gx, gy], dim=-1)
            base = self._v61_base_grid
        gsz = int(flow_m.shape[-1])
        # A2: flow (2ch) and alpha (1ch) ride ONE 3-channel interpolate. Bilinear
        # upsampling is per-channel independent, so this is bit-identical to the
        # two separate calls it replaces.
        up = torch.nn.functional.interpolate(
            torch.cat([flow_m, alpha_logits], dim=2).reshape(B * K, 3, gsz, gsz),
            size=(G, G),
            mode="bilinear",
            align_corners=True,
        )
        half_x = max(self._v6_xmax - self._v6_xmin, 1.0e-6) * 0.5
        half_y = max(self._v6_ymax - self._v6_ymin, 1.0e-6) * 0.5
        # A1: single broadcast subtraction. The old form materialised a
        # [B*K, G, G, 2] clone of the base grid and wrote into it in place, which
        # both allocated and forced extra autograd bookkeeping. permute() here is
        # a view, so only the result is allocated.
        scale = self._v61_scale
        if scale is None or (not scale.device == up.device) or (not scale.dtype == up.dtype):
            scale = torch.tensor([half_x, half_y], device=up.device, dtype=up.dtype)
            self._v61_scale = scale
        samp = base.unsqueeze(0) - up[:, 0:2].permute(0, 2, 3, 1) / scale
        img = cur_flat.reshape(B, 1, G, G).to(up.dtype).repeat_interleave(K, dim=0)
        warped = torch.nn.functional.grid_sample(
            img, samp, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        alpha = torch.sigmoid(up[:, 2:3])
        # A5 REVERTED - the clamp is LOAD-BEARING, do not remove it again.
        # The model never sees raw occupancy: skrl's RunningStandardScaler
        # standardises the whole observation inside PPO.act(), so cur_flat and
        # therefore warped are z-scored and routinely leave [0, 1] (measured
        # range [-4.4, 4.7] on N(0,1) input). clamp(0, 1) is an active
        # nonlinearity whose output feeds BOTH the 45-dim risk vector and the
        # K future tokens; dropping it moved scn16 by +0.6 pp.
        pred = (alpha * warped).clamp(0.0, 1.0)
        # A4: alpha maps are a probe/figure surface only (eval.py figure dump).
        self._last_alpha_maps = alpha.detach().reshape(B, K, G * G) if self._v61_expose else None
        return pred.reshape(B, K, G * G)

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
        cur_frame = bev_seq[:, -1, :]

        if self.HAS_ROLLOUT:
            flow_list = []
            alpha_list = []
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

                flow_list.append(self.future_flow_head(h))
                alpha_list.append(self.future_alpha_head(h))
                future_hiddens.append(h)

            future_hidden = h
            hidden_seq = torch.stack(future_hiddens, dim=1)
            # A4: no external consumer reads _future_hiddens_seq; keep the probe
            # surface only when explicitly exposed.
            self._future_hiddens_seq = hidden_seq.detach() if self._v61_expose else None
            B = int(states.shape[0])
            g = self.v61_flow_grid
            # A3 DROPPED: batching the two heads over K changed the cuBLAS
            # reduction order (~1e-5 in encode(), 0.6 pp in closed loop) for a
            # 1.5% wall-clock gain. Bit-exact reproducibility is worth more.
            flow_raw = torch.stack(flow_list, dim=1).reshape(B, self.future_steps, 2, g, g)
            alpha_raw = torch.stack(alpha_list, dim=1).reshape(B, self.future_steps, 1, g, g)
            flow_m = torch.tanh(flow_raw) * self._v61_max_disp
            pred_occ = self._v61_advect(cur_frame, flow_m, alpha_raw)
            self._last_flow_fields = flow_m.detach() if self._v61_expose else None
        else:
            future_hidden = None
            self._future_hiddens_seq = None
            pred_occ = None
            self._last_flow_fields = None

        current_token = self.current_obs_state_proj(current_obs_hidden).unsqueeze(1)
        if self.HAS_ROLLOUT:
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

        self._last_future_frame_logits = pred_occ
        self._last_current_obs_hidden = current_obs_hidden
        self._last_future_hidden = future_hidden
        self._last_decision_hidden = decision_hidden
        self._last_risk_vector = risk

        z = torch.cat([decision_hidden, goal_z, risk], dim=-1)
        return self.post(z)


# --- self-registration (registry.py untouched) ---
from . import registry as _hisaf_registry  # noqa: E402

for _k, _cls in (
    ("hisaf_v61", HiSAFModelV61),
    ("v61", HiSAFModelV61),
    ("v61_full", HiSAFModelV61),
):
    _hisaf_registry._MODEL_REGISTRY[_k] = _cls


# V7 piggyback: importing the V6.1 module also registers the V7 family, mirroring
# how hisaf_model_v6 pulls in V6.1. Keeps registry.py untouched.
try:  # noqa: SIM105
    from . import hisaf_model_v7  # noqa: F401
except Exception as _v7_exc:  # pragma: no cover
    print(f"[HiSAF][V7] registration skipped: {_v7_exc}")
