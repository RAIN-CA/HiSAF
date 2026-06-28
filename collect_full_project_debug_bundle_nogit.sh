#!/usr/bin/env bash
set -u

cd /home/dion/workplace/HiSAF/hisaf || exit 1
mkdir -p /home/dion/tmp

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_full_project_debug_nogit_${STAMP}"
ARCHIVE="/home/dion/tmp/hisaf_full_project_debug_nogit_${STAMP}.tar.gz"

rm -rf "$OUT_DIR" "$ARCHIVE"
mkdir -p \
  "$OUT_DIR/summary" \
  "$OUT_DIR/project_light" \
  "$OUT_DIR/focused_code" \
  "$OUT_DIR/official_isaaclab" \
  "$OUT_DIR/installed_runtime" \
  "$OUT_DIR/locomotion_3ms" \
  "$OUT_DIR/latest_runs" \
  "$OUT_DIR/logs" \
  "$OUT_DIR/diagnostics" \
  "$OUT_DIR/patch_backups" \
  "$OUT_DIR/indices"

cat > "$OUT_DIR/summary/REQUEST_CONTEXT.txt" <<'EOF'
Current severe issue:
- play_loco.sh 3 standalone locomotion can run normally.
- avoidance DirectRLEnv force-forward now moves but is much slower / different than standalone locomotion.
- avoidance policy with command hold repeatedly falls.
- Need full code/config analysis before further patches.

Primary debugging target:
- Solve velocity command / locomotion bridge mismatch.

Need compare:
1. Standalone manager-based locomotion task vs avoidance DirectRLEnv.
2. sim.dt / decimation / policy step frequency.
3. command manager resampling vs current velocity command update.
4. action scale / joint order / joint target application.
5. robot asset / actuator / reset state.
6. locomotion observation construction.
7. command frame convention.
8. 3ms prior training config and selected checkpoint metadata.
EOF

echo "============================================================"
echo "[HiSAF] Collect full project debug bundle WITHOUT git"
echo "OUT_DIR=${OUT_DIR}"
echo "ARCHIVE=${ARCHIVE}"
echo "============================================================"

echo "[1/9] Copy light project snapshot"

rsync -a \
  --exclude=".git" \
  --exclude="__pycache__" \
  --exclude="*.pyc" \
  --exclude=".pytest_cache" \
  --exclude=".mypy_cache" \
  --exclude=".ruff_cache" \
  --exclude=".vscode" \
  --exclude=".idea" \
  --exclude="tmp" \
  --exclude="logs" \
  --exclude="wandb" \
  --exclude="runs" \
  --exclude="outputs" \
  --exclude="*.pt" \
  --exclude="*.pth" \
  --exclude="*.ckpt" \
  --exclude="*.onnx" \
  --exclude="*.tfevents.*" \
  --exclude="events.out.tfevents.*" \
  --exclude="*.mp4" \
  --exclude="*.avi" \
  --exclude="*.mkv" \
  --exclude="*.png" \
  --exclude="*.jpg" \
  --exclude="*.jpeg" \
  --exclude="*.npy" \
  --exclude="*.npz" \
  ./ "$OUT_DIR/project_light/" 2>/dev/null || true

echo "[2/9] Copy focused project code"

cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/locomotion "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/learning "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/root_scripts"
cp -av ./*.sh "$OUT_DIR/focused_code/root_scripts/" 2>/dev/null || true
cp -av scripts "$OUT_DIR/focused_code/" 2>/dev/null || true

echo "[3/9] Copy official IsaacLab references"

mkdir -p "$OUT_DIR/official_isaaclab/scripts"
cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/rsl_rl \
  "$OUT_DIR/official_isaaclab/scripts/" 2>/dev/null || true
cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/skrl \
  "$OUT_DIR/official_isaaclab/scripts/" 2>/dev/null || true

mkdir -p "$OUT_DIR/official_isaaclab/source_refs"

{
  grep -RIl \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|UniformVelocityCommandCfg\|base_velocity\|JointPositionActionCfg\|RayCaster\|ContactSensor\|ArticulationCfg\|ImplicitActuatorCfg" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_assets \
    2>/dev/null || true

  grep -RIl \
    "CommandManager\|resampling_time_range\|decimation\|sim.dt\|control_dt\|policy_dt\|action_scale\|joint_pos" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    2>/dev/null || true
} | sort -u | head -n 300 | while read -r f; do
  rel="${f#/isaac-sim/workplace/IsaacLab/}"
  mkdir -p "$OUT_DIR/official_isaaclab/source_refs/$(dirname "$rel")"
  cp -av "$f" "$OUT_DIR/official_isaaclab/source_refs/$rel" 2>/dev/null || true
done

{
  echo "===== official reference copied files ====="
  find "$OUT_DIR/official_isaaclab" -type f | sort

  echo
  echo "===== official Go2 / command / action grep ====="
  grep -RIn \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|UniformVelocityCommandCfg\|base_velocity\|resampling_time_range\|JointPositionActionCfg\|action_scale\|decimation\|sim.dt\|policy" \
    "$OUT_DIR/official_isaaclab" 2>/dev/null || true
} > "$OUT_DIR/official_isaaclab/OFFICIAL_REFERENCE_INDEX.txt"

echo "[4/9] Copy installed runtime reference"

PY_SITE="$(python - <<'PY'
import site
paths = site.getsitepackages()
print(paths[0] if paths else "")
PY
)"

echo "$PY_SITE" > "$OUT_DIR/installed_runtime/python_site.txt"

if [ -n "$PY_SITE" ]; then
  cp -av "$PY_SITE/rsl_rl" "$OUT_DIR/installed_runtime/" 2>/dev/null || true
fi

python - <<'PY' > "$OUT_DIR/installed_runtime/python_runtime_info.txt" 2>&1 || true
import sys, torch, inspect
print("python:", sys.version)
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
try:
    from rsl_rl.modules import ActorCritic
    print("ActorCritic:", ActorCritic)
    print("ActorCritic signature:", inspect.signature(ActorCritic))
    print("ActorCritic file:", inspect.getsourcefile(ActorCritic))
except Exception as e:
    print("ActorCritic inspect failed:", repr(e))
try:
    import tensordict
    print("tensordict:", tensordict.__file__)
except Exception as e:
    print("tensordict inspect failed:", repr(e))
PY

echo "[5/9] Copy 3ms locomotion prior metadata/config"

THREE_MS_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624"

if [ -d "$THREE_MS_DIR" ]; then
  echo "$THREE_MS_DIR" > "$OUT_DIR/locomotion_3ms/selected_3ms_prior_dir.txt"

  find "$THREE_MS_DIR" -maxdepth 8 -type f \
    \( -name "*.txt" -o -name "*.md" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.sh" -o -name "*.py" \) \
    -exec cp --parents -av {} "$OUT_DIR/locomotion_3ms/" \; 2>/dev/null || true

  find "$THREE_MS_DIR" -maxdepth 8 -type f \
    \( -name "best.pt" -o -name "model_*.pt" -o -name "*.pt" \) \
    -printf "%p | %s bytes\n" 2>/dev/null | sort \
    > "$OUT_DIR/locomotion_3ms/selected_3ms_checkpoint_index.txt" || true
fi

find third_party/go2_locomotion -maxdepth 8 -type f \
  \( -name "*.txt" -o -name "*.md" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.sh" -o -name "*.py" \) \
  -exec cp --parents -av {} "$OUT_DIR/locomotion_3ms/all_priors_metadata/" \; 2>/dev/null || true

find third_party/go2_locomotion -maxdepth 8 -type f \
  \( -name "best.pt" -o -name "model_*.pt" -o -name "*.pt" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/locomotion_3ms/all_prior_checkpoints_index.txt" || true

find logs/rsl_rl -maxdepth 8 -type f \
  \( -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" -o -name "*.log" -o -name "*.sh" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 300 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/locomotion_3ms/rsl_rl_logs_configs/" 2>/dev/null || true

find logs/rsl_rl -maxdepth 8 -type f \
  \( -name "model_*.pt" -o -name "best.pt" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 300 \
  > "$OUT_DIR/locomotion_3ms/rsl_rl_checkpoint_index.txt" || true

echo "[6/9] Copy latest run configs and recent summaries"

find logs/skrl -maxdepth 5 -type d \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 120 \
  > "$OUT_DIR/latest_runs/skrl_run_dirs.txt" || true

find logs/skrl -maxdepth 8 -type f \
  \( -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" -o -name "*.log" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 200 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/latest_runs/skrl_configs/" 2>/dev/null || true

find logs/skrl -maxdepth 8 -type f \
  \( -name "best_agent.pt" -o -name "agent_*.pt" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/latest_runs/skrl_checkpoint_index.txt" || true

find /home/dion/tmp -maxdepth 1 -type d \
  \( -name "hisaf_rl_summary_*" -o -name "hisaf_loco_bridge_fixed_*" -o -name "hisaf_frequency_bridge_compare_*" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 8 | cut -d' ' -f2- \
  | while read -r d; do
      base="$(basename "$d")"
      mkdir -p "$OUT_DIR/latest_runs/tmp_summaries/$base"
      find "$d" -maxdepth 3 -type f \
        \( -name "*.md" -o -name "*.json" -o -name "*.txt" -o -name "*.patch" -o -name "*.log" \) \
        -exec cp --parents -av {} "$OUT_DIR/latest_runs/tmp_summaries/$base/" \; 2>/dev/null || true
    done || true

echo "[7/9] Copy recent logs and patch backups"

find tmp/loco_debug_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/logs/loco_debug_log_index.txt" || true

find tmp/loco_debug_logs -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 80 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

find tmp/stage_training_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/logs/stage_training_log_index.txt" || true

find tmp/stage_training_logs -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 40 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

find tmp/patch_backups -maxdepth 4 -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 300 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/patch_backups/" 2>/dev/null || true

find tmp/patch_backups -maxdepth 4 -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 500 \
  > "$OUT_DIR/patch_backups/patch_backup_index.txt" || true

echo "[8/9] Generate diagnostics"

{
  echo "################################################################################"
  echo "# 1. CURRENT AVOIDANCE DIRECT ENV"
  echo "################################################################################"
  grep -RIn \
    "class Go2AvoidanceEnvCfg\|class Go2AvoidanceEnv\|sim.dt\|dt =\|decimation\|episode_length_s\|_setup_scene\|UNITREE_GO2_CFG\|ArticulationCfg\|actuator\|stiffness\|damping\|init_state\|_reset_idx\|_pre_physics_step\|_apply_action\|_compute_locomotion_command\|_compute_locomotion_policy_target\|locomotion_command_w\|locomotion_desired_command_w\|command_smoothing_alpha\|publish_interval\|rate_limit\|selected_direction_ids\|selected_yaw_ids\|locomotion_policy.act\|set_joint_position_target\|default_joint_pos\|last_action" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance \
    source/hisaf/hisaf/locomotion \
    2>/dev/null || true

  echo
  echo "################################################################################"
  echo "# 2. MANAGER-BASED 3MS LOCOMOTION TASK CONFIG"
  echo "################################################################################"
  grep -RIn \
    "class .*Go2.*Locomotion\|sim.dt\|dt =\|decimation\|episode_length_s\|UniformVelocityCommandCfg\|resampling_time_range\|lin_vel_x\|lin_vel_y\|ang_vel_z\|heading_command\|rel_standing_envs\|JointPositionActionCfg\|action_scale\|policy\|base_lin_vel\|base_ang_vel\|projected_gravity\|velocity_commands\|joint_pos\|joint_vel\|last_action\|UNITREE_GO2_CFG\|actuator\|stiffness\|damping\|init_state" \
    source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic \
    2>/dev/null || true

  echo
  echo "################################################################################"
  echo "# 3. OFFICIAL ISAACLAB REFERENCES"
  echo "################################################################################"
  grep -RIn \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|sim.dt\|decimation\|UniformVelocityCommandCfg\|resampling_time_range\|lin_vel_x\|lin_vel_y\|ang_vel_z\|JointPositionActionCfg\|action_scale\|base_lin_vel\|base_ang_vel\|projected_gravity\|velocity_commands\|last_action\|actuator\|stiffness\|damping\|init_state" \
    "$OUT_DIR/official_isaaclab" \
    2>/dev/null || true

  echo
  echo "################################################################################"
  echo "# 4. PLAY PATHS"
  echo "################################################################################"
  grep -RIn \
    "play_loco\|play_locomotion_best\|play_force_forward\|play_policy\|CHECKPOINT\|RUN_DIR\|SCENARIO\|NUM_ENVS\|HEADLESS\|HISAF_FORCE_FORWARD_COMMAND\|HISAF_STRICT_LOCO_LOAD\|Isaac-HiSAF-Go2-Flat-Locomotion\|Isaac-HiSAF-Go2-Avoidance\|rsl_rl\|skrl\|play_with_hisaf_tasks\|play_hisaf_go2_avoidance" \
    play*.sh debug*.sh scripts source \
    2>/dev/null | head -n 1500 || true

  echo
  echo "################################################################################"
  echo "# 5. RSL-RL LOADER / OBS CONSTRUCTION"
  echo "################################################################################"
  grep -RIn \
    "class RslRlGo2FlatLocomotion\|build_isaaclab_go2_flat_obs\|TensorDict\|obs_groups\|load_state_dict\|act_inference\|root_lin_vel_b\|root_ang_vel_b\|projected_gravity_b\|locomotion_command\|joint_pos\|joint_vel\|last_action" \
    source/hisaf/hisaf/locomotion \
    "$OUT_DIR/installed_runtime/rsl_rl" \
    2>/dev/null || true

  echo
  echo "################################################################################"
  echo "# 6. RECENT LOG SYMPTOMS"
  echo "################################################################################"
  grep -RIn \
    "Loaded Go2 RSL-RL\|locomotion adapter loaded\|locomotion_policy:\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_command_0\|locomotion_desired_command_0\|locomotion_update_rate\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback\|fall\|fallen\|termination\|collision" \
    tmp/loco_debug_logs tmp/stage_training_logs logs 2>/dev/null | tail -n 1200 || true
} > "$OUT_DIR/diagnostics/deep_project_grep.txt"

{
  echo "===== go2_avoidance_env.py ====="
  nl -ba source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py | sed -n '1,980p'

  echo
  echo "===== go2_locomotion_adapter.py ====="
  nl -ba source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py | sed -n '1,460p'

  echo
  echo "===== manager-based locomotion files ====="
  find source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic -type f -name "*.py" | sort | while read -r f; do
    echo
    echo "===== $f ====="
    nl -ba "$f" | sed -n '1,420p'
  done

  echo
  echo "===== play scripts ====="
  for f in play.sh play_loco.sh play_locomotion_best.sh play_force_forward.sh play_policy_debug.sh play_policy_command_hold_visual.sh play_force_forward_3ms_hold_visual.sh; do
    if [ -f "$f" ]; then
      echo
      echo "===== $f ====="
      nl -ba "$f" | sed -n '1,260p'
    fi
  done
} > "$OUT_DIR/diagnostics/key_file_line_dumps.txt" 2>&1 || true

echo "[9/9] Static checks, indices, final tar"

{
  echo "===== Python compile ====="
  python -m py_compile \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py \
    source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    source/hisaf/hisaf/learning/models/registry.py \
    scripts/skrl/play.py \
    scripts/skrl/train.py || true

  echo
  echo "===== Bash syntax ====="
  find . -maxdepth 3 -type f -name "*.sh" | sort | while read -r f; do
    bash -n "$f" && echo "[OK] $f" || echo "[FAIL] $f"
  done
} > "$OUT_DIR/diagnostics/static_checks.log" 2>&1 || true

find source scripts -type f \
  \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/project_source_index.txt" || true

find . -maxdepth 3 -type f \
  \( -name "*.sh" -o -name "*.py" -o -name "*.yaml" -o -name "*.yml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/project_root_index.txt" || true

cat > "$OUT_DIR/summary/README.md" <<EOF
# HiSAF full project debug bundle without git

Created at: $(date --iso-8601=seconds)

Critical issue:
- Standalone play_loco.sh 3 works normally.
- Avoidance DirectRLEnv force-forward moves but is much slower / different.
- Avoidance policy with command hold repeatedly falls.

This bundle intentionally excludes git contents and git diff.

Primary files:
- diagnostics/deep_project_grep.txt
- diagnostics/key_file_line_dumps.txt
- diagnostics/static_checks.log
- focused_code/go2_avoidance/
- focused_code/locomotion/
- focused_code/go2_flat_locomotion_basic/
- official_isaaclab/
- installed_runtime/rsl_rl/
- locomotion_3ms/
- logs/
EOF

# record bundle file list before tar
find "$OUT_DIR" -type f -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/bundle_file_index.txt" || true

cd /home/dion/tmp || exit 1
tar -czf "$ARCHIVE" "$(basename "$OUT_DIR")"

echo
echo "============================================================"
echo "[HiSAF] Full project debug bundle ready"
ls -lh "$ARCHIVE"
echo "$ARCHIVE"
echo "============================================================"
