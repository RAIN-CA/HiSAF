#!/usr/bin/env bash
set -u

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"
TMP_ROOT="/home/dion/tmp"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${TMP_ROOT}/hisaf_project_next_experiment_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

echo "============================================================"
echo "[1/8] Clean old /home/dion/tmp HiSAF bundles"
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

mkdir -p "${OUT_DIR}"/{project,logs,run_metadata,official_refs,diagnostics}

cd "${HISAF_ROOT}" || {
  echo "[ERROR] Cannot cd to ${HISAF_ROOT}"
  exit 1
}

echo
echo "============================================================"
echo "[2/8] Copy project source and scripts"
echo "============================================================"

# Project code, excluding large/runtime/generated files.
rsync -a \
  --exclude ".git/" \
  --exclude "__pycache__/" \
  --exclude "*.pyc" \
  --exclude ".pytest_cache/" \
  --exclude ".mypy_cache/" \
  --exclude ".ruff_cache/" \
  --exclude ".cache/" \
  --exclude "logs/" \
  --exclude "tmp/" \
  --exclude "outputs/" \
  --exclude "wandb/" \
  --exclude "runs/" \
  --exclude "videos/" \
  --exclude "*.mp4" \
  --exclude "*.avi" \
  --exclude "*.mov" \
  --exclude "*.pt" \
  --exclude "*.pth" \
  --exclude "*.onnx" \
  --exclude "*.usd" \
  --exclude "*.usda" \
  --exclude "*.usdc" \
  ./ "${OUT_DIR}/project/"

echo
echo "============================================================"
echo "[3/8] Copy selected logs and configs, no weights/videos"
echo "============================================================"

mkdir -p "${OUT_DIR}/logs"

# Recent eval/play/debug logs.
if [ -d "tmp/eval_logs" ]; then
  mkdir -p "${OUT_DIR}/logs/eval_logs"
  find "tmp/eval_logs" -maxdepth 1 -type f \
    \( -name "*.log" -o -name "*.txt" \) \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 80 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp -a "{}" "${OUT_DIR}/logs/eval_logs/"
fi

if [ -d "tmp/loco_debug_logs" ]; then
  mkdir -p "${OUT_DIR}/logs/loco_debug_logs"
  find "tmp/loco_debug_logs" -maxdepth 1 -type f \
    \( -name "*.log" -o -name "*.txt" \) \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 80 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp -a "{}" "${OUT_DIR}/logs/loco_debug_logs/"
fi

if [ -d "tmp/stage_training_logs" ]; then
  mkdir -p "${OUT_DIR}/logs/stage_training_logs"
  find "tmp/stage_training_logs" -maxdepth 1 -type f \
    \( -name "*.log" -o -name "*.txt" \) \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 80 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp -a "{}" "${OUT_DIR}/logs/stage_training_logs/"
fi

# skrl run metadata/configs only.
if [ -d "logs/skrl/hisaf_go2_avoidance_direct" ]; then
  mkdir -p "${OUT_DIR}/logs/skrl_metadata"

  find "logs/skrl/hisaf_go2_avoidance_direct" -maxdepth 5 -type f \
    \( \
      -name "*.yaml" -o \
      -name "*.yml" -o \
      -name "*.json" -o \
      -name "*.txt" -o \
      -name "*.log" \
    \) \
    ! -path "*/checkpoints/*" \
    ! -path "*/videos/*" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 200 \
    | cut -d' ' -f2- \
    | while read -r f; do
        cp --parents -a "$f" "${OUT_DIR}/logs/skrl_metadata/" 2>/dev/null || true
      done

  find "logs/skrl/hisaf_go2_avoidance_direct" -path "*/checkpoints/*.pt" -type f \
    -printf "%T@ %p | %s bytes\n" 2>/dev/null \
    | sort -nr \
    > "${OUT_DIR}/run_metadata/checkpoint_index.txt" || true
fi

echo
echo "============================================================"
echo "[4/8] Record current important checkpoint paths"
echo "============================================================"

cat > "${OUT_DIR}/run_metadata/current_checkpoints.txt" <<EOF
LSTM official bridge best:
logs/skrl/hisaf_go2_avoidance_direct/2026-06-26_05-05-12_ppo_torch_official_bridge_3x3x3_lstm_2ms_8000iter_2048env/checkpoints/best_agent.pt

Go2 3ms locomotion prior:
third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt
EOF

echo
echo "============================================================"
echo "[5/8] Copy official IsaacLab reference snippets"
echo "============================================================"

mkdir -p "${OUT_DIR}/official_refs"

OFF_INDEX="${OUT_DIR}/official_refs/OFFICIAL_REFERENCE_INDEX.txt"
{
  echo "IsaacLab root: ${ISAACLAB_ROOT}"
  echo "Created: $(date)"
  echo
  echo "===== DirectRLEnv ====="
  grep -RIn "class DirectRLEnv\\|def step\\|def _pre_physics_step\\|def _apply_action\\|def _get_observations\\|def _get_rewards\\|def _get_dones\\|def _reset_idx" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/envs" 2>/dev/null || true

  echo
  echo "===== JointPositionAction ====="
  grep -RIn "class JointPositionAction\\|JointPositionActionCfg\\|processed_actions\\|raw_actions\\|scale\\|offset\\|clip\\|preserve_order" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/envs" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/managers" 2>/dev/null || true

  echo
  echo "===== Manager-based Go2 locomotion refs ====="
  grep -RIn "UNITREE_GO2_CFG\\|go2\\|Go2\\|JointPositionActionCfg\\|base_lin_vel\\|base_ang_vel\\|projected_gravity\\|velocity_commands\\|joint_pos_rel\\|joint_vel_rel\\|last_action" \
    "${ISAACLAB_ROOT}/source/isaaclab_tasks" \
    "${ISAACLAB_ROOT}/source/isaaclab_assets" 2>/dev/null | grep -Ei "go2|unitree|velocity|locomotion|rough|flat|mdp" || true
} > "${OFF_INDEX}"

# Copy referenced official files, bounded.
grep -Eoh "${ISAACLAB_ROOT}/[^:]+\.py" "${OFF_INDEX}" \
  | sort -u \
  | head -n 160 \
  | while read -r f; do
      rel="${f#${ISAACLAB_ROOT}/}"
      mkdir -p "${OUT_DIR}/official_refs/files/$(dirname "$rel")"
      cp -a "$f" "${OUT_DIR}/official_refs/files/$rel" 2>/dev/null || true
    done

echo
echo "============================================================"
echo "[6/8] Runtime/package metadata"
echo "============================================================"

python - <<'PY' > "${OUT_DIR}/run_metadata/python_runtime_info.txt" 2>&1
import sys, os, platform
print("python:", sys.executable)
print("version:", sys.version)
print("platform:", platform.platform())
print("cwd:", os.getcwd())

for name in ["torch", "skrl", "rsl_rl", "tensordict", "gymnasium", "isaaclab"]:
    try:
        mod = __import__(name)
        print(f"{name}: file={getattr(mod, '__file__', None)} version={getattr(mod, '__version__', None)}")
    except Exception as e:
        print(f"{name}: ERROR {e!r}")
PY

python - <<'PY' > "${OUT_DIR}/run_metadata/skrl_ppo_runner_sources.txt" 2>&1
import inspect
for item in [
    ("skrl.agents.torch.ppo", "PPO"),
    ("skrl.memories.torch", "RandomMemory"),
    ("skrl.utils.runner.torch", "Runner"),
]:
    mod_name, cls_name = item
    try:
        mod = __import__(mod_name, fromlist=[cls_name])
        cls = getattr(mod, cls_name)
        print("=" * 80)
        print(mod_name, cls_name, inspect.getfile(cls))
        print("=" * 80)
        print(inspect.getsource(cls))
    except Exception as e:
        print(f"ERROR {mod_name}.{cls_name}: {e!r}")
PY

echo
echo "============================================================"
echo "[7/8] Diagnostics summary"
echo "============================================================"

DIAG="${OUT_DIR}/diagnostics/diagnostics_summary.txt"
{
  echo "Bundle: ${OUT_DIR}"
  echo "Created: $(date)"
  echo "Hisaf root: ${HISAF_ROOT}"
  echo
  echo "===== git status, if available ====="
  git status --short 2>/dev/null || true
  echo
  echo "===== root scripts ====="
  ls -lh *.sh 2>/dev/null || true
  echo
  echo "===== action/model/bridge key lines ====="
  grep -RIn \
    "action_space =\\|vx_num_classes\\|vy_num_classes\\|yaw_num_classes\\|temporal_predictive_lstm\\|HiSAFPredictiveLSTMSharedModel\\|Go2OfficialJointPositionActionBridge\\|official_no_scale\\|HISAF_MODEL_TYPE\\|HISAF_CHECKPOINT\\|best_agent.pt\\|env.force_scenario" \
    "${OUT_DIR}/project" 2>/dev/null | head -n 1000 || true
  echo
  echo "===== recent checkpoint index head ====="
  head -n 40 "${OUT_DIR}/run_metadata/checkpoint_index.txt" 2>/dev/null || true
  echo
  echo "===== latest eval logs ====="
  find "${OUT_DIR}/logs" -type f | sort | head -n 200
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
