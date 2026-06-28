#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"
REGISTRY_FILE="source/hisaf/hisaf/learning/models/registry.py"
MODEL_FILE="source/hisaf/hisaf/learning/models/temporal_predictive_lstm.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/2ms_predictive_lstm_${STAMP}"
mkdir -p "$BK"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak" 2>/dev/null || true
cp -av "$REGISTRY_FILE" "$BK/registry.py.bak" 2>/dev/null || true

echo "============================================================"
echo "[1/5] Patch avoidance command speed to fixed 2.0m/s"
echo "============================================================"

python - <<'PY'
from pathlib import Path
import re

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

text = re.sub(r"base_command_vx\s*=\s*[-+0-9.]+", "base_command_vx = 2.000", text)
text = re.sub(r"max_command_vx\s*=\s*[-+0-9.]+", "max_command_vx = 2.000", text)

# Keep 3ms prior yaw range unless explicitly changed later.
# The user's current request is fixed forward speed = 2m/s, not reducing yaw range.
p.write_text(text)

print("[OK] patched base_command_vx/max_command_vx to 2.000")
PY

echo
echo "============================================================"
echo "[2/5] Create temporal_predictive_lstm model"
echo "============================================================"

cat > "$MODEL_FILE" <<'PY'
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
PY

echo "[OK] wrote $MODEL_FILE"

echo
echo "============================================================"
echo "[3/5] Register temporal_predictive_lstm aliases"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/learning/models/registry.py")
text = p.read_text()

if "HiSAFPredictiveLSTMSharedModel" not in text:
    text = text.replace(
        "from .temporal_predictive_transformer import HiSAFPredictiveTransformerSharedModel\n",
        "from .temporal_predictive_transformer import HiSAFPredictiveTransformerSharedModel\n"
        "from .temporal_predictive_lstm import HiSAFPredictiveLSTMSharedModel\n",
    )

insert_after = '    "rollout_transformer": HiSAFPredictiveTransformerSharedModel,\n'
if '"predictive_lstm"' not in text:
    text = text.replace(
        insert_after,
        insert_after
        '    "predictive_lstm": HiSAFPredictiveLSTMSharedModel,\n'
        '    "temporal_predictive_lstm": HiSAFPredictiveLSTMSharedModel,\n'
        '    "future_lstm": HiSAFPredictiveLSTMSharedModel,\n'
        '    "rollout_lstm": HiSAFPredictiveLSTMSharedModel,\n',
    )

p.write_text(text)
print("[OK] registry patched")
PY

echo
echo "============================================================"
echo "[4/5] Create old-pipeline two-stage training script for 2m/s predictive LSTM"
echo "============================================================"

cat > train_predictive_lstm_two_stage_2ms.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"

cd "${HISAF_ROOT}"
mkdir -p tmp/stage_training_logs

MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm}"
NUM_ENVS="${NUM_ENVS:-1024}"

STAGE_A_ITERS="${STAGE_A_ITERS:-4000}"
STAGE_B_ITERS="${STAGE_B_ITERS:-4000}"

STAGE_A_SCENARIOS="${STAGE_A_SCENARIOS:-0,1,2}"
STAGE_B_SCENARIOS="${STAGE_B_SCENARIOS:-0,1,2,3}"

STAGE_A_SUFFIX="${STAGE_A_SUFFIX:-stageA_static_predictive_lstm_2ms}"
STAGE_B_SUFFIX="${STAGE_B_SUFFIX:-stageB_dynamic_predictive_lstm_2ms_from_stageA}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
STAGE_A_LOG="tmp/stage_training_logs/${STAGE_A_SUFFIX}_${STAGE_A_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"
STAGE_B_LOG="tmp/stage_training_logs/${STAGE_B_SUFFIX}_${STAGE_B_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"

find_latest_stage_run() {
  local suffix="$1"
  find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 \
    -type d \
    -name "*_ppo_torch_${suffix}" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
}

run_stage_a() {
  echo "============================================================"
  echo "[HiSAF] Stage A static curriculum: predictive LSTM 2m/s"
  echo "MODEL_TYPE=${MODEL_TYPE}"
  echo "SCENARIOS=${STAGE_A_SCENARIOS}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "ITERS=${STAGE_A_ITERS}"
  echo "LOG=${STAGE_A_LOG}"
  echo "============================================================"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_A_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_A_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/train.py \
    --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_A_ITERS}" \
    --headless \
    2>&1 | tee "${STAGE_A_LOG}"
}

get_stage_a_best_ckpt() {
  local run_dir
  run_dir="$(find_latest_stage_run "${STAGE_A_SUFFIX}")"

  if [ -z "${run_dir:-}" ] || [ ! -d "${run_dir}" ]; then
    echo "[ERROR] Could not find Stage A run for suffix=${STAGE_A_SUFFIX}" >&2
    exit 1
  fi

  local ckpt="${run_dir}/checkpoints/best_agent.pt"
  if [ ! -f "${ckpt}" ]; then
    echo "[ERROR] Could not find Stage A best checkpoint: ${ckpt}" >&2
    find "${run_dir}/checkpoints" -maxdepth 1 -type f -name "*.pt" -printf "%f %p\n" 2>/dev/null | sort >&2 || true
    exit 1
  fi

  echo "${ckpt}"
}

run_stage_b() {
  local stage_a_ckpt="$1"

  echo "============================================================"
  echo "[HiSAF] Stage B dynamic curriculum from Stage A: predictive LSTM 2m/s"
  echo "MODEL_TYPE=${MODEL_TYPE}"
  echo "SCENARIOS=${STAGE_B_SCENARIOS}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "ITERS=${STAGE_B_ITERS}"
  echo "STAGE_A_CKPT=${stage_a_ckpt}"
  echo "LOG=${STAGE_B_LOG}"
  echo "============================================================"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_B_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_B_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${ISAACLAB_ROOT}/isaaclab.sh" -p scripts/skrl/train.py \
    --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_B_ITERS}" \
    --checkpoint "${stage_a_ckpt}" \
    --headless \
    2>&1 | tee "${STAGE_B_LOG}"
}

MODE="${1:-two_stage}"

case "${MODE}" in
  two_stage|all)
    run_stage_a
    STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  stage_a)
    run_stage_a
    ;;
  stage_b)
    STAGE_A_CKPT="${CHECKPOINT:-}"
    if [ -z "${STAGE_A_CKPT}" ]; then
      STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    fi
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  *)
    echo "Usage:"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh stage_a"
    echo "  bash train_predictive_lstm_two_stage_2ms.sh stage_b"
    exit 2
    ;;
esac

STAGE_A_RUN="$(find_latest_stage_run "${STAGE_A_SUFFIX}" || true)"
STAGE_B_RUN="$(find_latest_stage_run "${STAGE_B_SUFFIX}" || true)"

echo "============================================================"
echo "[HiSAF] Training finished"
echo "STAGE_A_LOG=${STAGE_A_LOG}"
echo "STAGE_B_LOG=${STAGE_B_LOG}"
echo "STAGE_A_RUN=${STAGE_A_RUN:-<none>}"
[ -n "${STAGE_A_RUN:-}" ] && [ -f "${STAGE_A_RUN}/checkpoints/best_agent.pt" ] && echo "STAGE_A_BEST=${STAGE_A_RUN}/checkpoints/best_agent.pt"
echo "STAGE_B_RUN=${STAGE_B_RUN:-<none>}"
[ -n "${STAGE_B_RUN:-}" ] && [ -f "${STAGE_B_RUN}/checkpoints/best_agent.pt" ] && echo "STAGE_B_BEST=${STAGE_B_RUN}/checkpoints/best_agent.pt"
echo "============================================================"
