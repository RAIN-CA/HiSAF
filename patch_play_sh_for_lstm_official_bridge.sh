#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

PLAY_SH="play.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/play_sh_lstm_official_bridge_${STAMP}"
mkdir -p "$BK"

cp -av "$PLAY_SH" "$BK/play.sh.bak"

cat > "$PLAY_SH" <<'PLAY'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# Usage:
#   bash play.sh [scenario] [num_envs]
#
# Examples:
#   bash play.sh 0 1
#   MODEL_TYPE=temporal_predictive_lstm CHECKPOINT=/path/to/best_agent.pt bash play.sh 0 1
#   HISAF_MODEL_TYPE=temporal_predictive_lstm HISAF_CHECKPOINT=/path/to/best_agent.pt bash play.sh 0 1

SCENARIO="${1:-0}"
NUM_ENVS="${2:-1}"

# Keep MODEL_TYPE and HISAF_MODEL_TYPE compatible.
MODEL_TYPE="${HISAF_MODEL_TYPE:-${MODEL_TYPE:-temporal_predictive_lstm}}"
export HISAF_MODEL_TYPE="$MODEL_TYPE"

# Latest trained LSTM official-bridge checkpoint.
DEFAULT_LSTM_CKPT="/home/dion/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-06-26_05-05-12_ppo_torch_official_bridge_3x3x3_lstm_2ms_8000iter_2048env/checkpoints/best_agent.pt"

# Optional user override:
#   CHECKPOINT=/path/to/agent.pt bash play.sh
#   HISAF_CHECKPOINT=/path/to/agent.pt bash play.sh
CHECKPOINT="${HISAF_CHECKPOINT:-${CHECKPOINT:-$DEFAULT_LSTM_CKPT}}"

# Official Go2 locomotion prior checkpoint used by the bridge.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Debug defaults: off for normal play.
export HISAF_SKIP_CHECKPOINT_LOAD="${HISAF_SKIP_CHECKPOINT_LOAD:-0}"
export HISAF_DEBUG_POLICY_COMMAND="${HISAF_DEBUG_POLICY_COMMAND:-0}"
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

if [ ! -f "$CHECKPOINT" ] && [ "${HISAF_SKIP_CHECKPOINT_LOAD}" != "1" ]; then
  echo "[HiSAF][ERROR] checkpoint not found:"
  echo "  $CHECKPOINT"
  echo
  echo "Available recent checkpoints:"
  find logs/skrl/hisaf_go2_avoidance_direct -path "*/checkpoints/*.pt" -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 20 \
    | cut -d' ' -f2-
  exit 1
fi

echo "============================================================"
echo "[HiSAF] play.sh"
echo "============================================================"
echo "SCENARIO=$SCENARIO"
echo "NUM_ENVS=$NUM_ENVS"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "CHECKPOINT=$CHECKPOINT"
echo "HISAF_SKIP_CHECKPOINT_LOAD=$HISAF_SKIP_CHECKPOINT_LOAD"
echo "HISAF_STRICT_LOCO_LOAD=$HISAF_STRICT_LOCO_LOAD"
echo "HISAF_DIRECT_LOCO_CLAMP_ACTION=$HISAF_DIRECT_LOCO_CLAMP_ACTION"
echo "============================================================"

# IsaacLab launcher. Keep this path explicit to avoid picking the wrong Python.
exec /isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  --headless="${HEADLESS:-false}" \
  env.force_scenario="$SCENARIO"
PLAY

chmod +x "$PLAY_SH"
bash -n "$PLAY_SH"

echo
echo "===== new play.sh head ====="
sed -n '1,120p' "$PLAY_SH"

echo
echo "[OK] play.sh patched"
echo "Backup: $BK/play.sh.bak"
