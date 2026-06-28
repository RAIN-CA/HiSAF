#!/usr/bin/env bash
set -u

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"
TMP_ROOT="/home/dion/tmp"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${TMP_ROOT}/hisaf_lstm_train_slow_debug_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

echo "============================================================"
echo "[1/8] Clean old /home/dion/tmp HiSAF debug leftovers"
echo "============================================================"

mkdir -p "${TMP_ROOT}"

find "${TMP_ROOT}" -maxdepth 1 -type f \
  \( \
    -name "hisaf_*.tar.gz" -o \
    -name "hisaf_*.txt" -o \
    -name "hisaf_*.log" -o \
    -name "asyncvilla_*.tar.gz" -o \
    -name "asyncvilla_*.txt" -o \
    -name "asyncvilla_*.log" \
  \) -print -delete 2>/dev/null || true

find "${TMP_ROOT}" -maxdepth 1 -type d \
  \( \
    -name "hisaf_*" -o \
    -name "asyncvilla_*" \
  \) -print -exec rm -rf {} + 2>/dev/null || true

mkdir -p "${OUT_DIR}"/{code,configs,logs,diagnostics,runtime,official_refs,profiles}

cd "${HISAF_ROOT}" || {
  echo "[ERROR] Cannot cd to ${HISAF_ROOT}"
  exit 1
}

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [ -e "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
    echo "[COPY] $src -> $dst"
  else
    echo "[MISS] $src"
  fi
}

echo
echo "============================================================"
echo "[2/8] Copy core code"
echo "============================================================"

copy_if_exists "train.sh" "${OUT_DIR}/code/train.sh"
copy_if_exists "play.sh" "${OUT_DIR}/code/play.sh"
copy_if_exists "scripts/skrl" "${OUT_DIR}/code/scripts/skrl"
copy_if_exists "source/hisaf/hisaf/tasks/direct/go2_avoidance" "${OUT_DIR}/code/tasks/direct/go2_avoidance"
copy_if_exists "source/hisaf/hisaf/locomotion" "${OUT_DIR}/code/locomotion"
copy_if_exists "source/hisaf/hisaf/learning/models" "${OUT_DIR}/code/learning/models"
copy_if_exists "source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic" "${OUT_DIR}/code/tasks/manager_based/go2_flat_locomotion_basic"

find . -maxdepth 1 -type f -name "*.sh" -print -exec cp -a {} "${OUT_DIR}/code/root_scripts/" \; 2>/dev/null || true

echo
echo "============================================================"
echo "[3/8] Copy recent train/play logs"
echo "============================================================"

mkdir -p "${OUT_DIR}/logs"

if [ -d "tmp/loco_debug_logs" ]; then
  mkdir -p "${OUT_DIR}/logs/loco_debug_logs"
  find "tmp/loco_debug_logs" -maxdepth 1 -type f \
    \( -name "*.log" -o -name "*.txt" \) \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 40 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp -a "{}" "${OUT_DIR}/logs/loco_debug_logs/"
fi

if [ -d "logs/skrl/hisaf_go2_avoidance_direct" ]; then
  mkdir -p "${OUT_DIR}/logs/skrl_recent"
  find "logs/skrl/hisaf_go2_avoidance_direct" -maxdepth 4 -type f \
    \( \
      -name "*.log" -o \
      -name "*.txt" -o \
      -name "*.yaml" -o \
      -name "*.yml" -o \
      -name "*.json" -o \
      -name "events.out.tfevents.*" \
    \) \
    ! -path "*/checkpoints/*" \
    ! -path "*/videos/*" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 120 \
    | cut -d' ' -f2- \
    | while read -r f; do
        cp --parents -a "$f" "${OUT_DIR}/logs/skrl_recent/" 2>/dev/null || true
      done
fi

echo
echo "============================================================"
echo "[4/8] Runtime and package source snapshots"
echo "============================================================"

python - <<'PY' > "${OUT_DIR}/runtime/python_runtime_info.txt" 2>&1
import sys, os, platform
print("python:", sys.executable)
print("version:", sys.version)
print("platform:", platform.platform())
print("cwd:", os.getcwd())
for name in ["torch", "skrl", "rsl_rl", "tensordict", "gymnasium"]:
    try:
        mod = __import__(name)
        print(f"{name}: file={getattr(mod, '__file__', None)} version={getattr(mod, '__version__', None)}")
    except Exception as e:
        print(f"{name}: ERROR {e!r}")
PY

python - <<'PY' > "${OUT_DIR}/runtime/skrl_memory_source.txt" 2>&1
import inspect
try:
    from skrl.memories.torch import RandomMemory
    print("RandomMemory:", RandomMemory)
    print("file:", inspect.getfile(RandomMemory))
    print(inspect.getsource(RandomMemory))
except Exception as e:
    print("ERROR:", repr(e))
PY

python - <<'PY' > "${OUT_DIR}/runtime/skrl_ppo_source.txt" 2>&1
import inspect
try:
    from skrl.agents.torch.ppo import PPO
    print("PPO:", PPO)
    print("file:", inspect.getfile(PPO))
    print(inspect.getsource(PPO))
except Exception as e:
    print("ERROR:", repr(e))
PY

python - <<'PY' > "${OUT_DIR}/runtime/rsl_rl_actor_critic_source.txt" 2>&1
import inspect
try:
    from rsl_rl.modules import ActorCritic
    print("ActorCritic:", ActorCritic)
    print("file:", inspect.getfile(ActorCritic))
    print("signature:", inspect.signature(ActorCritic))
    print(inspect.getsource(ActorCritic))
except Exception as e:
    print("ERROR:", repr(e))
PY

echo
echo "============================================================"
echo "[5/8] Static greps for rollout length / debug patches / slow paths"
echo "============================================================"

{
  echo "===== train configs / rollout / timesteps ====="
  grep -RIn \
    "rollouts\|memory_size\|num_steps_per_env\|timesteps\|MAX_ITERATIONS\|max_iterations\|experiment_name\|write_interval\|checkpoint_interval\|random_timesteps\|learning_starts" \
    train.sh scripts source/hisaf 2>/dev/null || true

  echo
  echo "===== debug patches / env vars ====="
  grep -RIn \
    "Memory.add_samples\|None debug patch\|HISAF_.*DEBUG\|LOCO_DEBUG\|OBS_DEBUG\|print(" \
    train.sh play.sh scripts source/hisaf 2>/dev/null || true

  echo
  echo "===== LSTM model hot path ====="
  grep -RIn \
    "class HiSAFPredictiveLSTMSharedModel\|future_steps\|history_lstm\|future_cell\|decision_decoder\|def compute\|def _forward_features\|for .*future" \
    source/hisaf/hisaf/learning/models/temporal_predictive_lstm.py \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    2>/dev/null || true

  echo
  echo "===== Direct env step hot path ====="
  grep -RIn \
    "def _pre_physics_step\|def _apply_action\|def _get_observations\|def _get_rewards\|def _get_dones\|def _reset_idx\|_update_dynamic_obstacles\|_compute_locomotion_policy_target\|_build_bev\|torch.cat\|for .*range" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance \
    source/hisaf/hisaf/locomotion \
    2>/dev/null || true
} > "${OUT_DIR}/diagnostics/static_grep_summary.txt"

echo
echo "============================================================"
echo "[6/8] Create a tiny timing/profiling runner script inside bundle"
echo "============================================================"

cat > "${OUT_DIR}/profiles/run_local_timing_checks.sh" <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

mkdir -p tmp/perf_logs

echo "============================================================"
echo "[A] Fastest LSTM one-iteration train timing, 4 envs"
echo "============================================================"

LOG="tmp/perf_logs/lstm_train_4env_1iter_$(date +%Y%m%d_%H%M%S).log"
SECONDS=0
MODEL_TYPE=temporal_predictive_lstm \
NUM_ENVS=4 \
MAX_ITERATIONS=1 \
HISAF_EXPERIMENT_SUFFIX=perf_lstm_4env_1iter \
bash train.sh 2>&1 | tee "$LOG"
echo "elapsed_seconds=$SECONDS" | tee -a "$LOG"

echo
echo "============================================================"
echo "[B] Transformer one-iteration train timing, 4 envs"
echo "============================================================"

LOG="tmp/perf_logs/transformer_train_4env_1iter_$(date +%Y%m%d_%H%M%S).log"
SECONDS=0
MODEL_TYPE=temporal_predictive_transformer \
NUM_ENVS=4 \
MAX_ITERATIONS=1 \
HISAF_EXPERIMENT_SUFFIX=perf_transformer_4env_1iter \
bash train.sh 2>&1 | tee "$LOG"
echo "elapsed_seconds=$SECONDS" | tee -a "$LOG"

echo
echo "============================================================"
echo "[C] LSTM play-only timing, 1 env, 200 steps"
echo "============================================================"

LOG="tmp/perf_logs/lstm_play_1env_200steps_$(date +%Y%m%d_%H%M%S).log"
SECONDS=0
HEADLESS=1 \
HISAF_MODEL_TYPE=temporal_predictive_lstm \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS=200 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID=2 \
HISAF_DEBUG_VY_ID=1 \
HISAF_DEBUG_WZ_ID=1 \
HISAF_LOCO_DEBUG=0 \
HISAF_LOCO_OBS_DEBUG=0 \
bash play.sh 0 1 2>&1 | tee "$LOG"
echo "elapsed_seconds=$SECONDS" | tee -a "$LOG"
SH2

chmod +x "${OUT_DIR}/profiles/run_local_timing_checks.sh"

echo
echo "============================================================"
echo "[7/8] Write diagnostics summary"
echo "============================================================"

DIAG="${OUT_DIR}/diagnostics/diagnostics_summary.txt"
{
  echo "Bundle: ${OUT_DIR}"
  echo "Created: $(date)"
  echo "Hisaf root: ${HISAF_ROOT}"
  echo
  echo "===== key current checks ====="
  echo
  echo "--- action space ---"
  grep -RIn "action_space =\|vx_num_classes\|vy_num_classes\|yaw_num_classes" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py 2>/dev/null || true

  echo
  echo "--- official bridge ---"
  grep -RIn "official_no_scale\|Go2OfficialJointPositionActionBridge\|build_isaaclab_go2_flat_obs\|joint_pos_rel\|joint_vel_rel" \
    source/hisaf/hisaf/locomotion source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "--- LSTM registry/model ---"
  grep -RIn "temporal_predictive_lstm\|predictive_lstm\|HiSAFPredictiveLSTMSharedModel\|policy_layer" \
    source/hisaf/hisaf/learning scripts/skrl 2>/dev/null || true

  echo
  echo "--- newest logs ---"
  find tmp logs/skrl/hisaf_go2_avoidance_direct -type f \
    \( -name "*.log" -o -name "*.txt" -o -name "*.yaml" \) \
    -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 80 || true

  echo
  echo "--- possible debug env var defaults in scripts ---"
  grep -RIn "HISAF_LOCO_DEBUG=1\|HISAF_LOCO_OBS_DEBUG=1\|HISAF_DEBUG_POLICY_COMMAND=1\|Memory.add_samples" \
    *.sh scripts source/hisaf 2>/dev/null || true
} > "$DIAG"

echo
echo "============================================================"
echo "[8/8] Create archive"
echo "============================================================"

cd "${TMP_ROOT}" || exit 1
tar -czf "${ARCHIVE}" "$(basename "${OUT_DIR}")"

echo
echo "============================================================"
echo "[DONE]"
echo "Archive: ${ARCHIVE}"
ls -lh "${ARCHIVE}"
echo
echo "Upload this file:"
echo "${ARCHIVE}"
echo "============================================================"
