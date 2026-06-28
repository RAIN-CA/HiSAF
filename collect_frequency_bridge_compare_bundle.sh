#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p /home/dion/tmp

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_frequency_bridge_compare_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

rm -rf "$OUT_DIR" "$ARCHIVE"
mkdir -p "$OUT_DIR"/{summary,focused_code,official_isaaclab,locomotion_3ms,logs,diagnostics,indices,git_state,latest_runs}

cat > "$OUT_DIR/summary/REQUEST_CONTEXT.txt" <<'EOF'
Current question:
- play_loco.sh 3 can move Go2 with stable 3ms locomotion.
- avoidance DirectRLEnv with fixed force-forward command can move now, but gait is staggered / unnatural.
- Since the 3ms locomotion prior should tolerate vx around 1.5m/s, suspect mismatch in command publishing frequency, control decimation, policy dt, command resampling, or velocity vector update mechanism.
- Need to compare:
  1. official / manager-based Go2 flat locomotion task command update frequency
  2. play_loco.sh 3 actual play path
  3. 3ms prior training config and logs
  4. current avoidance DirectRLEnv command update path
  5. current locomotion adapter action and observation path
- Potential fix after analysis:
  - publish velocity vector at locomotion-trained command frequency
  - keep old command when class/action unchanged
  - update only when high-level action changes
  - add zero-order hold / low-pass filter / command rate limiter
EOF

echo "============================================================"
echo "[HiSAF] Collect frequency bridge comparison bundle"
echo "OUT_DIR=$OUT_DIR"
echo "ARCHIVE=$ARCHIVE"
echo "============================================================"

# ------------------------------------------------------------
# 1. Focused project code
# ------------------------------------------------------------
mkdir -p "$OUT_DIR/focused_code"

cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/locomotion "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/learning "$OUT_DIR/focused_code/" 2>/dev/null || true
cp -av source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/scripts"
cp -av \
  play.sh \
  play_loco.sh \
  play_locomotion_best.sh \
  play_force_forward.sh \
  play_policy_debug.sh \
  debug_loco_headless_after_fix.sh \
  train_predictive_mixed_no_stageA.sh \
  train.sh \
  "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true

cp -av scripts/hisaf "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/skrl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/rsl_rl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true

# ------------------------------------------------------------
# 2. Official IsaacLab / RSL-RL reference code
# ------------------------------------------------------------
mkdir -p "$OUT_DIR/official_isaaclab"

cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/rsl_rl/play.py \
  "$OUT_DIR/official_isaaclab/rsl_rl_play.py" 2>/dev/null || true

cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
  "$OUT_DIR/official_isaaclab/rsl_rl_train.py" 2>/dev/null || true

cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/skrl/play.py \
  "$OUT_DIR/official_isaaclab/skrl_play.py" 2>/dev/null || true

cp -av /isaac-sim/workplace/IsaacLab/scripts/reinforcement_learning/skrl/train.py \
  "$OUT_DIR/official_isaaclab/skrl_train.py" 2>/dev/null || true

# Locate official Go2 / velocity locomotion files.
{
  echo "===== Official IsaacLab files mentioning Go2 / Unitree / velocity locomotion ====="
  grep -RIl \
    "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|velocity_commands\|base_velocity\|JointPositionActionCfg\|CommandTermCfg\|UniformVelocityCommandCfg" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_assets \
    2>/dev/null | sort

  echo
  echo "===== Official files mentioning decimation / dt / resampling_time_range ====="
  grep -RIl \
    "decimation\|dt =\|sim.dt\|physics_dt\|control_dt\|resampling_time_range\|policy_dt\|episode_length_s" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_assets \
    2>/dev/null | sort
} > "$OUT_DIR/official_isaaclab/reference_file_index.txt" || true

# Copy likely official task files.
grep -RIl \
  "UnitreeGo2\|Go2\|UNITREE_GO2_CFG\|UniformVelocityCommandCfg\|base_velocity\|JointPositionActionCfg" \
  /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
  /isaac-sim/workplace/IsaacLab/source/isaaclab_assets \
  2>/dev/null | head -n 120 | while read -r f; do
    rel="${f#/isaac-sim/workplace/IsaacLab/}"
    mkdir -p "$OUT_DIR/official_isaaclab/$(dirname "$rel")"
    cp -av "$f" "$OUT_DIR/official_isaaclab/$rel" 2>/dev/null || true
  done

# Copy rsl_rl installed ActorCritic and runner code for exact API.
PY_SITE="$(python - <<'PY'
import site
paths = site.getsitepackages()
print(paths[0] if paths else "")
PY
)"
if [ -n "$PY_SITE" ]; then
  mkdir -p "$OUT_DIR/official_isaaclab/installed_python"
  cp -av "$PY_SITE/rsl_rl" "$OUT_DIR/official_isaaclab/installed_python/" 2>/dev/null || true
fi

# ------------------------------------------------------------
# 3. 3ms locomotion training files, metadata, configs
# ------------------------------------------------------------
mkdir -p "$OUT_DIR/locomotion_3ms"

THREE_MS_DIR="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624"

if [ -d "$THREE_MS_DIR" ]; then
  echo "$THREE_MS_DIR" > "$OUT_DIR/locomotion_3ms/selected_3ms_prior_dir.txt"

  find "$THREE_MS_DIR" -maxdepth 5 -type f \
    \( -name "*.txt" -o -name "*.md" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.sh" \) \
    -exec cp --parents -av {} "$OUT_DIR/locomotion_3ms/" \; 2>/dev/null || true

  find "$THREE_MS_DIR" -maxdepth 5 -type f \
    \( -name "best.pt" -o -name "model_*.pt" -o -name "*.pt" \) \
    -printf "%p | %s bytes\n" 2>/dev/null | sort \
    > "$OUT_DIR/locomotion_3ms/checkpoints_index.txt" || true
fi

# Also include all saved prior metadata.
find third_party/go2_locomotion -maxdepth 6 -type f \
  \( -name "README.md" -o -name "train_metadata.txt" -o -name "play_this_prior.sh" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" \) \
  -exec cp --parents -av {} "$OUT_DIR/locomotion_3ms/all_prior_metadata/" \; 2>/dev/null || true

find third_party/go2_locomotion -maxdepth 6 -type f \
  \( -name "best.pt" -o -name "model_*.pt" -o -name "*.pt" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/locomotion_3ms/all_prior_checkpoints_index.txt" || true

# RSL-RL locomotion logs/configs if available.
find logs/rsl_rl -maxdepth 6 -type f \
  \( -name "params.yaml" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" -o -name "*.log" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 200 \
  > "$OUT_DIR/locomotion_3ms/rsl_rl_log_config_index.txt" || true

find logs/rsl_rl -maxdepth 6 -type f \
  \( -name "params.yaml" -o -name "*.yaml" -o -name "*.yml" -o -name "*.json" -o -name "*.txt" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 80 | cut -d' ' -f2- \
  | xargs -r -I{} cp --parents -av {} "$OUT_DIR/locomotion_3ms/rsl_rl_configs/" 2>/dev/null || true

# ------------------------------------------------------------
# 4. Latest avoidance/skrl run configs and summaries
# ------------------------------------------------------------
mkdir -p "$OUT_DIR/latest_runs"

LATEST_SKRL_RUN="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d \
  -name "*current_stage_dual_hidden_predictive_5step_3ms_basic_reward_8000iter_2048env" \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

if [ -n "$LATEST_SKRL_RUN" ] && [ -d "$LATEST_SKRL_RUN" ]; then
  echo "$LATEST_SKRL_RUN" > "$OUT_DIR/latest_runs/latest_avoidance_run_dir.txt"
  cp -av "$LATEST_SKRL_RUN/params" "$OUT_DIR/latest_runs/avoidance_params" 2>/dev/null || true
  find "$LATEST_SKRL_RUN" -maxdepth 4 -type f \
    -printf "%p | %s bytes\n" 2>/dev/null | sort \
    > "$OUT_DIR/latest_runs/latest_avoidance_files.txt" || true
fi

find /home/dion/tmp -maxdepth 1 -type d \
  \( -name "hisaf_rl_summary_*2048env*" -o -name "hisaf_loco_bridge_fixed_*" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 5 | cut -d' ' -f2- \
  | while read -r d; do
      base="$(basename "$d")"
      mkdir -p "$OUT_DIR/latest_runs/tmp_summaries/$base"
      cp -av "$d/summary_metrics.md" "$OUT_DIR/latest_runs/tmp_summaries/$base/" 2>/dev/null || true
      cp -av "$d/summary_metrics.json" "$OUT_DIR/latest_runs/tmp_summaries/$base/" 2>/dev/null || true
      cp -av "$d/metadata" "$OUT_DIR/latest_runs/tmp_summaries/$base/" 2>/dev/null || true
      cp -av "$d/diagnostics" "$OUT_DIR/latest_runs/tmp_summaries/$base/" 2>/dev/null || true
    done || true

# ------------------------------------------------------------
# 5. Recent logs
# ------------------------------------------------------------
find tmp/loco_debug_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 100 \
  > "$OUT_DIR/logs/loco_debug_log_index.txt" || true

find tmp/loco_debug_logs -type f \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 30 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

find tmp/stage_training_logs -type f \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 100 \
  > "$OUT_DIR/logs/stage_training_log_index.txt" || true

# ------------------------------------------------------------
# 6. Deep diagnostics grep: frequency, dt, command publishing
# ------------------------------------------------------------
{
  echo "===== A. Current avoidance DirectRLEnv frequency / command / smoothing path ====="
  grep -RIn \
    "decimation\|dt =\|sim.dt\|physics_dt\|control_dt\|episode_length_s\|_pre_physics_step\|_apply_action\|_compute_locomotion_command\|command_smoothing_alpha\|locomotion_command_w\|target_cmd\|selected_direction_ids\|selected_yaw_ids\|locomotion_policy.act\|set_joint_position_target" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance \
    source/hisaf/hisaf/locomotion \
    2>/dev/null || true

  echo
  echo "===== B. Current avoidance cfg values ====="
  grep -RIn \
    "base_command_vx\|max_command_vx\|max_command_wz\|direction_num_classes\|yaw_num_classes\|command_smoothing_alpha\|locomotion_mode\|locomotion_policy_path\|reward_profile\|dynamic_obstacle" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance \
    2>/dev/null || true

  echo
  echo "===== C. Manager-based HiSAF Go2 locomotion task frequency / command config ====="
  grep -RIn \
    "decimation\|dt =\|sim.dt\|physics_dt\|control_dt\|episode_length_s\|resampling_time_range\|UniformVelocityCommandCfg\|base_velocity\|lin_vel_x\|lin_vel_y\|ang_vel_z\|JointPositionActionCfg\|action_scale\|policy" \
    source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic \
    2>/dev/null || true

  echo
  echo "===== D. Official IsaacLab reference frequency / command config ====="
  grep -RIn \
    "decimation\|dt =\|sim.dt\|physics_dt\|control_dt\|episode_length_s\|resampling_time_range\|UniformVelocityCommandCfg\|base_velocity\|lin_vel_x\|lin_vel_y\|ang_vel_z\|JointPositionActionCfg\|action_scale\|policy" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_assets \
    2>/dev/null | head -n 1000 || true

  echo
  echo "===== E. play_loco.sh 3 / rsl_rl play path ====="
  grep -RIn \
    "play_loco\|3ms\|Isaac-HiSAF-Go2-Flat-Locomotion-Basic\|checkpoint\|load_run\|load_checkpoint\|rsl_rl\|play_with_hisaf_tasks\|num_envs\|headless" \
    play_loco.sh play_locomotion_best.sh scripts/rsl_rl scripts/hisaf \
    2>/dev/null || true

  echo
  echo "===== F. RSL-RL runner / command manager update references ====="
  grep -RIn \
    "CommandManager\|resampling_time_range\|compute\|update\|dt\|decimation\|act_inference\|policy" \
    /isaac-sim/workplace/IsaacLab/source/isaaclab \
    /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks \
    "$PY_SITE/rsl_rl" \
    2>/dev/null | head -n 1200 || true

  echo
  echo "===== G. 3ms metadata / config values ====="
  grep -RIn \
    "3ms\|decimation\|dt\|sim.dt\|control\|policy\|resampling\|command\|lin_vel_x\|ang_vel_z\|action_scale\|num_steps_per_env\|model_48750\|48750" \
    third_party/go2_locomotion \
    logs/rsl_rl \
    source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic \
    2>/dev/null | head -n 1200 || true

  echo
  echo "===== H. Latest loco debug command/action velocity lines ====="
  grep -RIn \
    "locomotion_command_mean\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|selected_direction_ids\|selected_yaw_ids" \
    tmp/loco_debug_logs 2>/dev/null | tail -n 300 || true
} > "$OUT_DIR/diagnostics/frequency_command_compare_grep.txt"

# ------------------------------------------------------------
# 7. Create a small local introspection script for later use
# ------------------------------------------------------------
cat > "$OUT_DIR/diagnostics/LOCAL_COMMANDS_TO_RUN.txt" <<'EOF'
Useful local commands after analysis:

1. Show current avoidance timing/config:
grep -n "decimation\|sim.dt\|command_smoothing_alpha\|base_command_vx\|max_command_wz\|_compute_locomotion_command\|locomotion_command_w" \
  source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py

2. Show manager-based 3ms locomotion config:
grep -RIn "decimation\|sim.dt\|resampling_time_range\|lin_vel_x\|lin_vel_y\|ang_vel_z\|JointPositionActionCfg\|action_scale" \
  source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic

3. Show official Go2 locomotion config:
grep -RIn "UnitreeGo2\|UniformVelocityCommandCfg\|resampling_time_range\|decimation\|JointPositionActionCfg\|action_scale" \
  /isaac-sim/workplace/IsaacLab/source/isaaclab_tasks | head -n 200
EOF

# ------------------------------------------------------------
# 8. Static checks
# ------------------------------------------------------------
{
  echo "===== Python compile ====="
  python -m py_compile \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py \
    source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    scripts/skrl/play.py \
    scripts/skrl/train.py || true

  echo
  echo "===== Bash syntax ====="
  for f in \
    play.sh play_loco.sh play_locomotion_best.sh play_force_forward.sh play_policy_debug.sh \
    debug_loco_headless_after_fix.sh train_predictive_mixed_no_stageA.sh \
    scripts/hisaf/play_hisaf_go2_avoidance.sh; do
    [ -f "$f" ] && bash -n "$f" && echo "[OK] $f" || true
  done
} > "$OUT_DIR/diagnostics/static_checks.log" 2>&1

# ------------------------------------------------------------
# 9. Indices / git
# ------------------------------------------------------------
find source scripts -type f \
  \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/project_code_files.txt"

find . -maxdepth 2 -type f -name "*.sh" -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/root_scripts.txt"

find "$OUT_DIR" -type f -printf "%p | %s bytes\n" 2>/dev/null | sort \
  > "$OUT_DIR/indices/bundle_files.txt"

git status --short > "$OUT_DIR/git_state/git_status_short.txt" 2>/dev/null || true
git diff --stat > "$OUT_DIR/git_state/git_diff_stat.txt" 2>/dev/null || true
git diff > "$OUT_DIR/git_state/git_diff.patch" 2>/dev/null || true
git log --oneline -n 160 > "$OUT_DIR/git_state/git_log_oneline.txt" 2>/dev/null || true

# ------------------------------------------------------------
# 10. README
# ------------------------------------------------------------
cat > "$OUT_DIR/summary/README.md" <<EOF
# HiSAF frequency / command bridge comparison bundle

Created at: $(date --iso-8601=seconds)

Purpose:
- Compare play_loco.sh 3 stable locomotion with current avoidance DirectRLEnv bridge.
- Inspect whether staggered gait is caused by command publishing frequency / decimation / smoothing mismatch.
- Include 3ms prior training metadata/configs and official IsaacLab locomotion task references.

Important files:
- diagnostics/frequency_command_compare_grep.txt
- focused_code/go2_avoidance/go2_avoidance_env.py
- focused_code/locomotion/go2_locomotion_adapter.py
- focused_code/go2_flat_locomotion_basic/
- official_isaaclab/reference_file_index.txt
- official_isaaclab/
- locomotion_3ms/
- logs/
- git_state/git_diff.patch

Expected next patch after inspection:
- Add command hold / rate limiter / command resampling layer.
- Match command publish interval to locomotion task command resampling frequency when appropriate.
- Only update command when high-level discrete action changes or at a lower command rate.
EOF

# ------------------------------------------------------------
# 11. Pack
# ------------------------------------------------------------
cd /home/dion/tmp
tar -czf "$ARCHIVE" "$(basename "$OUT_DIR")"

echo
echo "============================================================"
echo "[HiSAF] Frequency bridge compare bundle ready"
ls -lh "$ARCHIVE"
echo "$ARCHIVE"
echo "============================================================"
