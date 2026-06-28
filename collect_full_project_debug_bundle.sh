#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p /home/dion/tmp

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_full_project_debug_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

rm -rf "$OUT_DIR" "$ARCHIVE"
mkdir -p "$OUT_DIR"/{
summary,
project_light,
focused_code,
official_isaaclab,
installed_runtime,
locomotion_3ms,
latest_runs,
logs,
diagnostics,
patch_backups,
indices,
git_state
}

cat > "$OUT_DIR/summary/REQUEST_CONTEXT.txt" <<'EOF'
Current severe issue:
- play_loco.sh 3 standalone locomotion can run normally at 3ms prior.
- avoidance DirectRLEnv bridge has been fixed to load RslRlGo2FlatLocomotion and can move with force-forward.
- However:
  1. bash play_policy_command_hold_visual.sh causes Go2 to repeatedly fall.
  2. bash play_force_forward_3ms_hold_visual.sh walks, but speed/gait is far from standalone play_loco.sh 3.
- Need full code/config analysis before further patches.

Primary debugging target:
- Solve velocity command / locomotion bridge mismatch.

Need compare:
1. Standalone manager-based locomotion task vs avoidance DirectRLEnv:
   - sim.dt
   - decimation
   - policy step frequency
   - command manager resampling
   - action scale
   - joint order
   - robot asset / actuator config
   - reset state
   - observation construction
   - last_action handling
   - command frame/body/world convention
2. RSL-RL ActorCritic loader/inference in DirectRLEnv:
   - TensorDict obs
   - obs_groups
   - state_dict loading
   - act_inference output interpretation
3. Current avoidance speed command layer:
   - selected_direction_ids / selected_yaw_ids
   - desired command vs published command
   - hold/rate-limit patch
   - smoothing / update frequency
4. Latest play scripts and logs:
   - play_loco.sh 3
   - play_force_forward_3ms_hold_visual.sh
   - play_policy_command_hold_visual.sh
5. 3ms prior training files:
   - config
   - metadata
   - command range
   - selected checkpoint
EOF

echo "============================================================"
echo "[HiSAF] Collect full project debug bundle"
echo "OUT_DIR=$OUT_DIR"
echo "ARCHIVE=$ARCHIVE"
echo "============================================================"

# ------------------------------------------------------------
# 1. Light full project snapshot
# ------------------------------------------------------------
echo "[1/10] Copy light project snapshot"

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
  ./ "$OUT_DIR/project_light/"

# ------------------------------------------------------------
# 2. Focused project code
# ------------------------------------------------------------
echo "[2/10] Copy focused project code"

mkdir -p "$OUT_DIR/focused_code"

cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/locomotion "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/learning "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/scripts"
cp -av \
  *.sh \
  "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts "$OUT_DIR/focused_code/" 2>/dev/null || true

# ------------------------------------------------------------
# 3. Official IsaacLab references
# ------------------------------------------------------------
echo "[3/10] Copy official IsaacLab references"

mkdir -p "$OUT_DIR/official_isaaclab/scripts"
cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/rsl_rl \
  "$OUT_DIR/official_isaaclab/scripts/" 2>/dev/null || true
cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/skrl \
  "$OUT_DIR/official_isaaclab/scripts/" 2>/dev/null || true

mkdir -p "$OUT_DIR/official_isaaclab/source"

# Copy likely relevant IsaacLab task/asset files.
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
  mkdir -p "$OUT_DIR/official_isaaclab/source/$(dirname "$rel")"
  cp -av "$f" "$OUT_DIR/official_isaaclab/source/$rel" 2>/dev/null || true
done

{
  echo "===== Official files copied candidates ====="
  find "$OUT_DIR/official_isaaclab" -type f | sort

  echo
  echo "===== IsaacLab Go2 / command / action grep source index ====="
  grep -RIn \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|UniformVelocityCommandCfg\|base_velocity\|resampling_time_range\|JointPositionActionCfg\|action_scale\|decimation\|sim.dt\|policy" \
    "$OUT_DIR/official_isaaclab" 2>/dev/null || true
} > "$OUT_DIR/official_isaaclab/OFFICIAL_REFERENCE_INDEX.txt"

# ------------------------------------------------------------
# 4. Installed runtime code
# ------------------------------------------------------------
echo "[4/10] Copy installed runtime code"

mkdir -p "$OUT_DIR/installed_runtime"

PY_SITE="$(python - <<'PY'
import site
paths = site.getsitepackages()
print(paths[0] if paths else "")
PY
)"

if [ -n "$PY_SITE" ]; then
  echo "$PY_SITE" > "$OUT_DIR/installed_runtime/python_site.txt"
  cp -av "$PY_SITE/rsl_rl" "$OUT_DIR/installed_runtime/" 2>/dev/null || true
  cp -av "$PY_SITE/skrl" "$OUT_DIR/installed_runtime/" 2>/dev/null || true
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

# ------------------------------------------------------------
# 5. 3ms locomotion prior training files and metadata
# ------------------------------------------------------------
echo "[5/10] Copy 3ms locomotion metadata/config"

mkdir -p "$OUT_DIR/locomotion_3ms"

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

# RSL-RL locomotion run configs/logs, not checkpoint weights.
find logs/rsl_rl -maxdepth 8 -type f \
  \( -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" -o -name "*.log" -o -name "*.sh" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 300 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/locomotion_3ms/rsl_rl_logs_configs/" 2>/dev/null || true

find logs/rsl_rl -maxdepth 8 -type f \
  \( -name "model_*.pt" -o -name "best.pt" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 300 \
  > "$OUT_DIR/locomotion_3ms/rsl_rl_checkpoint_index.txt" || true

# ------------------------------------------------------------
# 6. Latest runs/configs
# ------------------------------------------------------------
echo "[6/10] Copy latest run configs"

mkdir -p "$OUT_DIR/latest_runs"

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

# Copy latest /home/dion/tmp summary dirs.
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

# ------------------------------------------------------------
# 7. Logs
# ------------------------------------------------------------
echo "[7/10] Copy recent logs"

mkdir -p "$OUT_DIR/logs"

find tmp/loco_debug_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/logs/loco_debug_log_index.txt" || true

find tmp/loco_debug_logs -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 60 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

find tmp/stage_training_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/logs/stage_training_log_index.txt" || true

find tmp/stage_training_logs -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 30 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

# Isaac Sim recent logs index only, and a few recent logs.
KIT_LOG_DIR="/home/dion/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/isaacsim/kit/logs/Kit/Isaac-Sim/5.1"
find "$KIT_LOG_DIR" -type f -name "*.log" \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 80 \
  > "$OUT_DIR/logs/isaacsim_kit_log_index.txt" || true

find "$KIT_LOG_DIR" -type f -name "*.log" \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 5 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

# ------------------------------------------------------------
# 8. Patch backups
# ------------------------------------------------------------
echo "[8/10] Copy patch backups"

find tmp/patch_backups -maxdepth 4 -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 300 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/patch_backups/" 2>/dev/null || true

find tmp/patch_backups -maxdepth 4 -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 500 \
  > "$OUT_DIR/patch_backups/patch_backup_index.txt" || true

# ------------------------------------------------------------
# 9. Deep diagnostics greps
# ------------------------------------------------------------
echo "[9/10] Generate diagnostics"

{
  echo "################################################################################"
  echo "# 1. CURRENT AVOIDANCE DIRECT ENV: timing / command / locomotion / reset / asset"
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
  echo "# 3. OFFICIAL ISAACLAB GO2 / LOCOMOTION REFERENCE"
  echo "################################################################################"
  grep -RIn \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|sim.dt\|decimation\|UniformVelocityCommandCfg\|resampling_time_range\|lin_vel_x\|lin_vel_y\|ang_vel_z\|JointPositionActionCfg\|action_scale\|base_lin_vel\|base_ang_vel\|projected_gravity\|velocity_commands\|last_action\|actuator\|stiffness\|damping\|init_state" \
    "$OUT_DIR/official_isaaclab" \
    2>/dev/null || true

  echo
  echo "################################################################################"
  echo "# 4. PLAY PATHS COMPARISON"
  echo "################################################################################"
  grep -RIn \
    "play_loco\|play_locomotion_best\|play_force_forward\|play_policy\|CHECKPOINT\|RUN_DIR\|SCENARIO\|NUM_ENVS\|HEADLESS\|HISAF_FORCE_FORWARD_COMMAND\|HISAF_STRICT_LOCO_LOAD\|Isaac-HiSAF-Go2-Flat-Locomotion\|Isaac-HiSAF-Go2-Avoidance\|rsl_rl\|skrl\|play_with_hisaf_tasks\|play_hisaf_go2_avoidance" \
    . \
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

  echo
  echo "################################################################################"
  echo "# 7. CURRENT GIT DIFF STAT"
  echo "################################################################################"
  git diff --stat 2>/dev/null || true
} > "$OUT_DIR/diagnostics/deep_project_grep.txt"

# Generate selected file snippets with line numbers.
{
  echo "===== go2_avoidance_env.py ====="
  nl -ba source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py | sed -n '1,920p'

  echo
  echo "===== go2_locomotion_adapter.py ====="
  nl -ba source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py | sed -n '1,420p'

  echo
  echo "===== manager-based locomotion files ====="
  find source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic -type f -name "*.py" | sort | while read -r f; do
    echo
    echo "===== $f ====="
    nl -ba "$f" | sed -n '1,360p'
  done

  echo
  echo "===== play.sh ====="
  [ -f play.sh ] && nl -ba play.sh | sed -n '1,220p'

  echo
  echo "===== play_loco.sh ====="
  [ -f play_loco.sh ] && nl -ba play_loco.sh | sed -n '1,220p'

  echo
  echo "===== scripts/hisaf/play_hisaf_go2_avoidance.sh ====="
  [ -f scripts/hisaf/play_hisaf_go2_avoidance.sh ] && nl -ba scripts/hisaf/play_hisaf_go2_avoidance.sh | sed -n '1,260p'
} > "$OUT_DIR/diagnostics/key_file_line_dumps.txt" 2>&1 || true

# ------------------------------------------------------------
# 10. Static checks, indices, git
# ------------------------------------------------------------
echo "[10/10] Static checks and pack"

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

find "$OUT_DIR" -type f -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/bundle_file_index.txt" || true

git status --short > "$OUT_DIR/git_state/git_status_short.txt" 2>/dev/null || true
git diff --stat > "$OUT_DIR/git_state/git_diff_stat.txt" 2>/dev/null || true
git diff > "$OUT_DIR/git_state/git_diff.patch" 2>/dev/null || true
git log --oneline -n 220 > "$OUT_DIR/git_state/git_log_oneline.txt" 2>/dev/null || true

cat > "$OUT_DIR/summary/README.md" <<EOF
# HiSAF full project debug bundle

Created at: $(date --iso-8601=seconds)

Critical current issue:
- Standalone play_loco.sh 3 works normally.
- Avoidance DirectRLEnv force-forward now moves but is much slower / different than standalone locomotion.
- Avoidance policy with command hold repeatedly falls.

Primary files to inspect:
- diagnostics/deep_project_grep.txt
- diagnostics/key_file_line_dumps.txt
- diagnostics/static_checks.log
- git_state/git_diff.patch
- focused_code/go2_avoidance/go2_avoidance_env.py
- focused_code/locomotion/go2_locomotion_adapter.py
- focused_code/go2_flat_locomotion_basic/
- official_isaaclab/
- installed_runtime/rsl_rl/
- locomotion_3ms/
- logs/

Main hypothesis list:
1. Command vector publishing/update mismatch.
2. Observation construction mismatch vs manager-based obs manager.
3. Robot asset/actuator/reset mismatch.
4. Last action/action scale/joint target mismatch.
5. Body/world command frame mismatch.
6. Recent command hold/rate-limit patch causing unintended behavior.
EOF

cd /home/dion/tmp
tar -czf "$ARCHIVE" "$(basename "$OUT_DIR")"

echo
echo "============================================================"
echo "[HiSAF] Full project debug bundle ready"
ls -lh "$ARCHIVE"
echo "$ARCHIVE"
echo "============================================================"
