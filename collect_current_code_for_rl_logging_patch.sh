#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_code_for_rl_logging_patch_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

rm -rf "$OUT_DIR" "$ARCHIVE"
mkdir -p "$OUT_DIR"/{project_code,focused_code,latest_experiment,locomotion,diagnostics,indices,git_state,summary,tmp_logs}

echo "============================================================"
echo "[HiSAF] Collect current code for RL logging patch"
echo "OUT_DIR=$OUT_DIR"
echo "============================================================"

# ------------------------------------------------------------
# 1. Summary context
# ------------------------------------------------------------
cat > "$OUT_DIR/summary/REQUEST_CONTEXT.txt" <<'EOF'
Current request:
- Verify that the latest project code changes are actually applied:
  1. predictive transformer uses current observation hidden + final future rollout hidden
  2. final decision uses cross attention over both hidden states
  3. future rollout horizon is 5
  4. locomotion uses 3ms checkpoint
  5. high-level speed output is raised to 3m/s
  6. dynamic obstacles enter/exit from farther positions
  7. dynamic obstacles appear once per episode, no loop respawn
  8. current-stage reward uses simplified/basic ABS-style reward

Next requested patch:
- Add RL experiment parameter logging into the training script.
- Make training outputs easy to analyze after completion:
  - run config
  - task/model/reward/scenario config
  - RL hyperparameters
  - checkpoint index
  - TensorBoard scalar extraction
  - success/collision/offroad/fall/timeout metrics if present
  - train log summary
EOF

# ------------------------------------------------------------
# 2. Light full project code snapshot
# ------------------------------------------------------------
echo "[INFO] Copying light project code snapshot ..."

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
  ./ "$OUT_DIR/project_code/"

# ------------------------------------------------------------
# 3. Focused code
# ------------------------------------------------------------
echo "[INFO] Copying focused model/task/reward/script code ..."

mkdir -p "$OUT_DIR/focused_code/models"
cp -av source/hisaf/hisaf/learning/models/*.py "$OUT_DIR/focused_code/models/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/go2_avoidance"
cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/locomotion"
cp -av source/hisaf/hisaf/locomotion "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/manager_based_locomotion"
cp -av source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic "$OUT_DIR/focused_code/manager_based_locomotion/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/scripts"
cp -av train.sh play.sh play_loco.sh train_predictive_mixed_no_stageA.sh apply_current_stage_task_patch.sh \
  "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/skrl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/rsl_rl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/hisaf "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true

# ------------------------------------------------------------
# 4. Locomotion prior metadata and checkpoint pointers
# ------------------------------------------------------------
echo "[INFO] Copying locomotion prior metadata ..."

find third_party/go2_locomotion -maxdepth 5 -type f \
  \( -name "README.md" -o -name "train_metadata.txt" -o -name "play_this_prior.sh" \) \
  -exec cp --parents -av {} "$OUT_DIR/locomotion/" \; 2>/dev/null || true

find third_party/go2_locomotion -maxdepth 5 -type f \
  \( -name "best.pt" -o -name "model_*.pt" \) \
  -printf "%p | %s bytes\n" 2>/dev/null \
  | sort > "$OUT_DIR/locomotion/checkpoint_index.txt" || true

# ------------------------------------------------------------
# 5. Latest experiment logs / run pointers
# ------------------------------------------------------------
echo "[INFO] Indexing latest predictive experiments ..."

find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d \
  -name "*predictive*" \
  -printf "%T@ %p\n" 2>/dev/null \
  | sort -nr \
  | head -n 20 > "$OUT_DIR/latest_experiment/recent_predictive_runs.txt" || true

LATEST_RUN="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d \
  -name "*predictive*" \
  -printf "%T@ %p\n" 2>/dev/null \
  | sort -nr \
  | head -n 1 \
  | cut -d' ' -f2- || true)"

if [ -n "$LATEST_RUN" ] && [ -d "$LATEST_RUN" ]; then
  echo "$LATEST_RUN" > "$OUT_DIR/latest_experiment/latest_run_dir.txt"
  find "$LATEST_RUN" -maxdepth 4 -type f -printf "%p | %s bytes\n" 2>/dev/null \
    | sort > "$OUT_DIR/latest_experiment/latest_run_files_index.txt" || true
  cp -av "$LATEST_RUN/params" "$OUT_DIR/latest_experiment/" 2>/dev/null || true
  cp -av "$LATEST_RUN"/*.yaml "$OUT_DIR/latest_experiment/" 2>/dev/null || true
  cp -av "$LATEST_RUN"/*.txt "$OUT_DIR/latest_experiment/" 2>/dev/null || true
fi

find tmp/stage_training_logs -type f \
  \( -name "*predictive*.log" -o -name "*current_stage*.log" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null \
  | sort -nr > "$OUT_DIR/tmp_logs/predictive_logs_index.txt" || true

# Copy recent small logs only
find tmp/stage_training_logs -type f \
  \( -name "*predictive*.log" -o -name "*current_stage*.log" \) \
  -printf "%T@ %p\n" 2>/dev/null \
  | sort -nr \
  | head -n 10 \
  | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/tmp_logs/" 2>/dev/null || true

# ------------------------------------------------------------
# 6. Verification greps
# ------------------------------------------------------------
echo "[INFO] Generating verification greps ..."

{
  echo "===== predictive transformer verification ====="
  grep -RIn \
    "future_steps = 5\|current_obs_hidden\|future_hidden\|decision_memory\|decision_decoder\|_last_current_obs_hidden\|_last_future_hidden\|_last_decision_hidden\|future_frame_head\|predicted_frame_encoder" \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py 2>/dev/null || true

  echo
  echo "===== model registry ====="
  grep -RIn \
    "predictive_transformer\|temporal_predictive_transformer\|HiSAFPredictiveTransformerSharedModel" \
    source/hisaf/hisaf/learning/models 2>/dev/null || true

  echo
  echo "===== 3ms locomotion / speed config ====="
  grep -RIn \
    "rsl_rl_checkpoint\|hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624\|base_command_vx\|max_command_vx\|max_command_wz\|locomotion_policy_path\|RslRlGo2FlatLocomotion" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance source/hisaf/hisaf/locomotion 2>/dev/null || true

  echo
  echo "===== dynamic obstacle single pass / farther spawn-exit ====="
  grep -RIn \
    "dynamic_obstacle_single_pass\|dynamic_obstacle_spawn_y_margin\|dynamic_obstacle_exit_y_margin\|_respawn_dynamic_obstacles\|obstacle_spawn_timer\|left_scene" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "===== reward profile / basic reward ====="
  grep -RIn \
    "reward_profile\|basic_abs\|compute_basic_abs_reward\|reward_progress_weight\|reward_goal_distance_delta_weight\|reward_collision_weight\|reward_out_of_road_weight\|reward_fall_weight\|reward_reached_goal_weight" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "===== metrics already in env ====="
  grep -RIn \
    "reached_goal_rate\|collision_rate\|out_of_road_rate\|fall_rate\|timeout_rate\|mean_goal_dist_on_done\|extras\|episode/" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance scripts/skrl 2>/dev/null || true

  echo
  echo "===== training script env vars ====="
  grep -RIn \
    "HISAF_MODEL_TYPE\|HISAF_EXPERIMENT_SUFFIX\|HISAF_ENABLED_SCENARIOS\|max_iterations\|num_envs\|TensorBoard\|EventAccumulator\|scalars" \
    train*.sh scripts/skrl scripts/hisaf 2>/dev/null || true
} > "$OUT_DIR/diagnostics/verification_grep.txt"

# ------------------------------------------------------------
# 7. Static checks
# ------------------------------------------------------------
echo "[INFO] Running static checks ..."

{
  echo "===== python compile focused files ====="
  python -m py_compile \
    source/hisaf/hisaf/learning/models/base.py \
    source/hisaf/hisaf/learning/models/registry.py \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py \
    source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py \
    scripts/skrl/train.py \
    scripts/skrl/play.py || true

  echo
  echo "===== bash syntax ====="
  for f in train.sh play.sh play_loco.sh train_predictive_mixed_no_stageA.sh collect_current_predictive_metrics.sh apply_current_stage_task_patch.sh; do
    [ -f "$f" ] && bash -n "$f" && echo "[OK] $f" || true
  done
} > "$OUT_DIR/diagnostics/static_checks.log" 2>&1

# ------------------------------------------------------------
# 8. File indices
# ------------------------------------------------------------
find source scripts -type f \
  \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" \
  | sort > "$OUT_DIR/indices/code_files_index.txt" 2>/dev/null || true

find . -maxdepth 2 -type f -name "*.sh" -printf "%p | %s bytes\n" \
  | sort > "$OUT_DIR/indices/root_shell_scripts.txt" 2>/dev/null || true

# ------------------------------------------------------------
# 9. Git state
# ------------------------------------------------------------
git status --short > "$OUT_DIR/git_state/git_status_short.txt" 2>/dev/null || true
git diff --stat > "$OUT_DIR/git_state/git_diff_stat.txt" 2>/dev/null || true
git diff > "$OUT_DIR/git_state/git_diff.patch" 2>/dev/null || true
git log --oneline -n 200 > "$OUT_DIR/git_state/git_log_oneline.txt" 2>/dev/null || true

# ------------------------------------------------------------
# 10. README
# ------------------------------------------------------------
cat > "$OUT_DIR/summary/README.md" <<EOF
# HiSAF Code Bundle for RL Logging Patch

This bundle is for verifying current project changes and then patching training scripts to record RL experiment parameters and metrics.

## Main files to inspect

- focused_code/models/temporal_predictive_transformer.py
- focused_code/models/registry.py
- focused_code/go2_avoidance/go2_avoidance_env.py
- focused_code/go2_avoidance/go2_avoidance_basic_reward.py
- focused_code/locomotion/go2_locomotion_adapter.py
- focused_code/scripts/train_predictive_mixed_no_stageA.sh
- focused_code/scripts/play.sh
- diagnostics/verification_grep.txt
- diagnostics/static_checks.log
- latest_experiment/
- tmp_logs/

## User's requested next patch

Add automatic RL experiment logging into training:
- save launch command and env vars
- save model/task/reward/scenario config
- save RL hyperparameters
- save git diff/status
- save checkpoint index
- extract TensorBoard scalars after training
- summarize success/collision/offroad/fall/timeout metrics if available
EOF

# ------------------------------------------------------------
# 11. Pack
# ------------------------------------------------------------
echo "[INFO] Packing archive ..."
cd /home/dion/tmp
tar -czf "$ARCHIVE" "$(basename "$OUT_DIR")"

echo
echo "============================================================"
echo "[HiSAF] Bundle ready"
ls -lh "$ARCHIVE"
echo "$ARCHIVE"
echo "============================================================"
