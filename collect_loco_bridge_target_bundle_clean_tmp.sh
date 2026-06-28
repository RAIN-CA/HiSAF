#!/usr/bin/env bash
set -u

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"
TMP_ROOT="/home/dion/tmp"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${TMP_ROOT}/hisaf_loco_bridge_target_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

echo "============================================================"
echo "[1/7] Clean old /home/dion/tmp HiSAF debug leftovers"
echo "============================================================"

mkdir -p "${TMP_ROOT}"

# 只清理 HiSAF/AsyncViLLA 相关临时产物，不碰非项目文件。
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

mkdir -p "${OUT_DIR}"/{target_code,direct_env,locomotion,manager_loco,learning,scripts,configs,logs,official_refs,diagnostics,runtime}

cd "${HISAF_ROOT}" || {
  echo "[ERROR] Cannot cd to ${HISAF_ROOT}"
  exit 1
}

echo
echo "============================================================"
echo "[2/7] Copy target HiSAF code"
echo "============================================================"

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

# Direct avoidance env: 重点分析速度命令、动作解码、locomotion target、reset/termination
copy_if_exists "source/hisaf/hisaf/tasks/direct/go2_avoidance" "${OUT_DIR}/direct_env/go2_avoidance"

# Locomotion bridge / adapter: 重点分析 obs/action/joint order/RSL-RL API
copy_if_exists "source/hisaf/hisaf/locomotion" "${OUT_DIR}/locomotion"

# Manager-based Go2 locomotion: 对齐 old prior 的训练/播放管线
copy_if_exists "source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic" "${OUT_DIR}/manager_loco/go2_flat_locomotion_basic"

# Learning models: transformer + lstm + registry/base，确认 9维 action 输出
copy_if_exists "source/hisaf/hisaf/learning/models" "${OUT_DIR}/learning/models"

# RL scripts and launch scripts
copy_if_exists "scripts/skrl" "${OUT_DIR}/scripts/skrl"
copy_if_exists "scripts/hisaf" "${OUT_DIR}/scripts/hisaf"
find . -maxdepth 1 -type f -name "*.sh" -print -exec cp -a {} "${OUT_DIR}/scripts/" \; 2>/dev/null || true

# Python package metadata if present
copy_if_exists "source/hisaf/hisaf/__init__.py" "${OUT_DIR}/target_code/hisaf_init.py"
copy_if_exists "source/hisaf/setup.py" "${OUT_DIR}/target_code/source_hisaf_setup.py"
copy_if_exists "pyproject.toml" "${OUT_DIR}/target_code/pyproject.toml"

echo
echo "============================================================"
echo "[3/7] Copy locomotion prior metadata/config only, no checkpoint weights"
echo "============================================================"

PRIOR_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624"
if [ -d "${PRIOR_DIR}" ]; then
  mkdir -p "${OUT_DIR}/configs/locomotion_prior_3ms"
  find "${PRIOR_DIR}" -maxdepth 3 -type f \
    \( \
      -name "*.yaml" -o \
      -name "*.yml" -o \
      -name "*.json" -o \
      -name "*.toml" -o \
      -name "*.txt" -o \
      -name "*.log" -o \
      -name "*.py" \
    \) \
    ! -name "*.pt" \
    ! -name "*.pth" \
    ! -name "*.onnx" \
    -print -exec cp --parents -a {} "${OUT_DIR}/configs/locomotion_prior_3ms/" \; 2>/dev/null || true

  find "${PRIOR_DIR}" -maxdepth 4 -type f \
    \( -name "*.pt" -o -name "*.pth" -o -name "*.onnx" \) \
    -printf "%p | %s bytes\n" \
    > "${OUT_DIR}/configs/locomotion_prior_3ms/checkpoint_index.txt" 2>/dev/null || true
else
  echo "[MISS] ${PRIOR_DIR}" | tee "${OUT_DIR}/configs/locomotion_prior_3ms_missing.txt"
fi

echo
echo "============================================================"
echo "[4/7] Copy relevant recent logs, not videos/checkpoints"
echo "============================================================"

mkdir -p "${OUT_DIR}/logs"

# 复制最近的调试日志
if [ -d "tmp/loco_debug_logs" ]; then
  mkdir -p "${OUT_DIR}/logs/loco_debug_logs"
  find "tmp/loco_debug_logs" -maxdepth 1 -type f \
    \( -name "*.log" -o -name "*.txt" \) \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 30 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp -a "{}" "${OUT_DIR}/logs/loco_debug_logs/"
fi

# 复制最近 skrl run 的 config，不复制 checkpoints/videos
if [ -d "logs/skrl/hisaf_go2_avoidance_direct" ]; then
  mkdir -p "${OUT_DIR}/logs/skrl_run_configs"
  find "logs/skrl/hisaf_go2_avoidance_direct" -maxdepth 3 -type f \
    \( -name "config.yaml" -o -name "params.yaml" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" \) \
    ! -path "*/checkpoints/*" \
    ! -path "*/videos/*" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 80 \
    | cut -d' ' -f2- \
    | xargs -r -I{} cp --parents -a "{}" "${OUT_DIR}/logs/skrl_run_configs/"
fi

echo
echo "============================================================"
echo "[5/7] Copy official IsaacLab references for action/obs/Go2"
echo "============================================================"

mkdir -p "${OUT_DIR}/official_refs"

# 官方 RL scripts
copy_if_exists "${ISAACLAB_ROOT}/scripts/reinforcement_learning/rsl_rl" "${OUT_DIR}/official_refs/scripts_reinforcement_learning_rsl_rl"
copy_if_exists "${ISAACLAB_ROOT}/scripts/reinforcement_learning/skrl" "${OUT_DIR}/official_refs/scripts_reinforcement_learning_skrl"

# 官方源码片段索引和目标文件复制
OFF_INDEX="${OUT_DIR}/official_refs/OFFICIAL_REFERENCE_INDEX.txt"
{
  echo "IsaacLab root: ${ISAACLAB_ROOT}"
  echo
  echo "===== action manager / JointPositionAction ====="
  grep -RIn \
    "class JointPositionAction\\|JointPositionActionCfg\\|processed_actions\\|raw_actions\\|scale\\|offset\\|clip\\|preserve_order" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/envs" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/managers" \
    "${ISAACLAB_ROOT}/source/isaaclab/isaaclab/assets" \
    2>/dev/null || true

  echo
  echo "===== observation terms ====="
  grep -RIn \
    "def base_lin_vel\\|def base_ang_vel\\|def projected_gravity\\|def generated_commands\\|def joint_pos\\|def joint_vel\\|def last_action" \
    "${ISAACLAB_ROOT}/source/isaaclab_tasks" \
    "${ISAACLAB_ROOT}/source/isaaclab" \
    2>/dev/null || true

  echo
  echo "===== Go2 / Unitree / locomotion task refs ====="
  grep -RIn \
    "UNITREE_GO2_CFG\\|Go2\\|go2\\|Unitree\\|unitree\\|VelocityCommand\\|base_velocity\\|JointPositionActionCfg\\|joint_names\\|preserve_order\\|asset_name=\"robot\"\\|asset_name='robot'" \
    "${ISAACLAB_ROOT}/source/isaaclab_tasks" \
    "${ISAACLAB_ROOT}/source/isaaclab_assets" \
    2>/dev/null || true
} > "${OFF_INDEX}"

# 根据 grep 结果复制一批最相关文件
grep -Eoh "${ISAACLAB_ROOT}/[^:]+\.py" "${OFF_INDEX}" \
  | sort -u \
  | head -n 120 \
  | while read -r f; do
      rel="${f#${ISAACLAB_ROOT}/}"
      mkdir -p "${OUT_DIR}/official_refs/files/$(dirname "$rel")"
      cp -a "$f" "${OUT_DIR}/official_refs/files/$rel" 2>/dev/null || true
    done

echo
echo "============================================================"
echo "[6/7] Runtime package snapshots and diagnostics"
echo "============================================================"

mkdir -p "${OUT_DIR}/runtime"

python - <<'PY' > "${OUT_DIR}/runtime/python_runtime_info.txt" 2>&1
import sys, os, inspect
print("python:", sys.executable)
print("version:", sys.version)
for name in ["torch", "skrl", "rsl_rl", "tensordict", "isaaclab"]:
    try:
        mod = __import__(name)
        print(f"{name}: file={getattr(mod, '__file__', None)} version={getattr(mod, '__version__', None)}")
    except Exception as e:
        print(f"{name}: ERROR {e!r}")
PY

python - <<'PY' > "${OUT_DIR}/runtime/rsl_rl_actor_critic_source.txt" 2>&1
import inspect
try:
    from rsl_rl.modules import ActorCritic
    print("ActorCritic signature:", inspect.signature(ActorCritic))
    print(inspect.getsource(ActorCritic))
except Exception as e:
    print("ERROR:", repr(e))
PY

python - <<'PY' > "${OUT_DIR}/runtime/skrl_agent_load_source.txt" 2>&1
import inspect
try:
    import skrl.agents.torch.base as base
    print("skrl base file:", base.__file__)
    print(inspect.getsource(base.Agent.load))
except Exception as e:
    print("ERROR:", repr(e))
PY

DIAG="${OUT_DIR}/diagnostics/diagnostics_summary.txt"
{
  echo "============================================================"
  echo "Bundle: ${OUT_DIR}"
  echo "Created: $(date)"
  echo "============================================================"
  echo
  echo "===== key files ====="
  find "${OUT_DIR}" -maxdepth 5 -type f | sort
  echo
  echo "===== current env action/command/loco lines ====="
  grep -RIn \
    "action_space\\|vx_num_classes\\|vy_num_classes\\|yaw_num_classes\\|base_command_vx\\|max_command_vx\\|max_command_vy\\|max_command_wz\\|_select_command_from_action\\|_compute_locomotion_command\\|_compute_locomotion_policy_target\\|HISAF_DIRECT_LOCO_CLAMP_ACTION\\|set_joint_position_target\\|locomotion_action_scale" \
    "${OUT_DIR}/direct_env" \
    "${OUT_DIR}/locomotion" \
    2>/dev/null || true
  echo
  echo "===== model output lines ====="
  grep -RIn \
    "policy_layer\\|num_actions\\|temporal_predictive_lstm\\|HiSAFPredictiveTransformerSharedModel\\|HiSAFPredictiveLSTMSharedModel" \
    "${OUT_DIR}/learning" \
    2>/dev/null || true
  echo
  echo "===== logs speed/action highlights ====="
  grep -RIn \
    "locomotion_command_0\\|obs_0_command_slice_9_12\\|locomotion_action_absmax\\|joint_delta_absmax\\|root_lin_vel_b_0\\|root_pos_w_0\\|Traceback\\|RuntimeError" \
    "${OUT_DIR}/logs" \
    2>/dev/null | head -n 1000 || true
} > "${DIAG}"

echo
echo "============================================================"
echo "[7/7] Create archive"
echo "============================================================"

cd "${TMP_ROOT}" || exit 1
tar -czf "${ARCHIVE}" "$(basename "${OUT_DIR}")"

echo
echo "============================================================"
echo "[DONE]"
echo "Archive: ${ARCHIVE}"
ls -lh "${ARCHIVE}"
echo "Upload this file:"
echo "${ARCHIVE}"
echo "============================================================"
