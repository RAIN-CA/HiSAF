#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_loco_debug_code_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

rm -rf "$OUT_DIR" "$ARCHIVE"
mkdir -p "$OUT_DIR"/{project_code,focused_code,diagnostics,indices,git_state,latest_runs,latest_summaries,logs,summary}

cat > "$OUT_DIR/summary/REQUEST_CONTEXT.txt" <<'EOF'
Current debugging request:
- Visual play shows Go2 standing still.
- Need to check whether model -> velocity command -> 3ms locomotion checkpoint -> joint action path is broken.
- Inspect current project code first.
- Then return command-line patches/scripts:
  1. headless diagnostic script for log-based checks
  2. visual play diagnostic script for server-side launch
  3. fixed play script if needed

Important things to verify:
- play.sh points to latest best_agent.pt from 2048-env run.
- env uses temporal_predictive_transformer.
- task uses RSL-RL 3ms locomotion checkpoint, not fallback stand policy.
- locomotion adapter loads checkpoint correctly.
- locomotion command tensor is nonzero.
- locomotion action is nonzero.
- action is actually applied to robot joints.
EOF

echo "============================================================"
echo "[HiSAF] Collect locomotion-debug code bundle"
echo "OUT_DIR=$OUT_DIR"
echo "ARCHIVE=$ARCHIVE"
echo "============================================================"

# ------------------------------------------------------------
# 1. Light full project snapshot, no heavy artifacts
# ------------------------------------------------------------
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
# 2. Focused files
# ------------------------------------------------------------
mkdir -p "$OUT_DIR/focused_code"

mkdir -p "$OUT_DIR/focused_code/models"
cp -av source/hisaf/hisaf/learning/models/*.py "$OUT_DIR/focused_code/models/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/go2_avoidance"
cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/locomotion"
cp -av source/hisaf/hisaf/locomotion "$OUT_DIR/focused_code/" 2>/dev/null || true

mkdir -p "$OUT_DIR/focused_code/scripts"
cp -av play.sh train.sh train_predictive_mixed_no_stageA.sh play_loco.sh \
  "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/hisaf "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/skrl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true
cp -av scripts/rsl_rl "$OUT_DIR/focused_code/scripts/" 2>/dev/null || true

# ------------------------------------------------------------
# 3. Latest run/checkpoint pointers
# ------------------------------------------------------------
{
  echo "===== latest predictive runs ====="
  find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d \
    \( -name "*predictive*" -o -name "*current_stage*" \) \
    -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 30

  echo
  echo "===== latest checkpoints ====="
  find logs/skrl/hisaf_go2_avoidance_direct -type f \
    \( -name "best_agent.pt" -o -name "agent_*.pt" \) \
    -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 50
} > "$OUT_DIR/latest_runs/run_checkpoint_index.txt"

# Copy latest params only, not checkpoints.
LATEST_RUN="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 -type d \
  \( -name "*predictive*" -o -name "*current_stage*" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

if [ -n "$LATEST_RUN" ] && [ -d "$LATEST_RUN" ]; then
  echo "$LATEST_RUN" > "$OUT_DIR/latest_runs/latest_run_dir.txt"
  cp -av "$LATEST_RUN/params" "$OUT_DIR/latest_runs/" 2>/dev/null || true
  find "$LATEST_RUN" -maxdepth 4 -type f -printf "%p | %s bytes\n" 2>/dev/null \
    | sort > "$OUT_DIR/latest_runs/latest_run_files_index.txt"
fi

# ------------------------------------------------------------
# 4. Latest /home/dion/tmp summaries
# ------------------------------------------------------------
find /home/dion/tmp -maxdepth 1 -type f \
  \( -name "hisaf_rl_summary_*.tar.gz" -o -name "hisaf_*metrics*.tar.gz" -o -name "hisaf_*code*.tar.gz" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 50 \
  > "$OUT_DIR/latest_summaries/tmp_archive_index.txt" || true

LATEST_SUMMARY="$(find /home/dion/tmp -maxdepth 1 -type d \
  -name "hisaf_rl_summary_current_stage_dual_hidden_predictive_5step_3ms_basic_reward_8000iter_2048env_*" \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"

if [ -n "$LATEST_SUMMARY" ] && [ -d "$LATEST_SUMMARY" ]; then
  cp -av "$LATEST_SUMMARY/summary_metrics.md" "$OUT_DIR/latest_summaries/" 2>/dev/null || true
  cp -av "$LATEST_SUMMARY/summary_metrics.json" "$OUT_DIR/latest_summaries/" 2>/dev/null || true
  cp -av "$LATEST_SUMMARY/metadata" "$OUT_DIR/latest_summaries/" 2>/dev/null || true
  cp -av "$LATEST_SUMMARY/checkpoints/checkpoint_index.txt" "$OUT_DIR/latest_summaries/" 2>/dev/null || true
fi

# ------------------------------------------------------------
# 5. Relevant logs and grep summaries
# ------------------------------------------------------------
find tmp/stage_training_logs -type f \
  \( -name "*current_stage*.log" -o -name "*predictive*.log" -o -name "*play*.log" \) \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr | head -n 80 \
  > "$OUT_DIR/logs/stage_log_index.txt" || true

find tmp/stage_training_logs -type f \
  \( -name "*current_stage*.log" -o -name "*predictive*.log" -o -name "*play*.log" \) \
  -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 8 | cut -d' ' -f2- \
  | xargs -r -I{} cp -av {} "$OUT_DIR/logs/" 2>/dev/null || true

{
  echo "===== play.sh checkpoint target ====="
  grep -n "RUN_DIR\|CHECKPOINT\|SUFFIX\|MODEL_TYPE\|play_hisaf_go2_avoidance" play.sh 2>/dev/null || true

  echo
  echo "===== env locomotion config ====="
  grep -RIn "locomotion_mode\|locomotion_policy_path\|base_command_vx\|max_command_vx\|max_command_wz\|RslRlGo2FlatLocomotion\|JointPDStand\|locomotion_policy.act\|last_locomotion_action\|locomotion_command" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance source/hisaf/hisaf/locomotion scripts/hisaf 2>/dev/null || true

  echo
  echo "===== action application / control path ====="
  grep -RIn "_pre_physics_step\|_apply_action\|set_joint\|joint_pos\|joint_position\|action_scale\|processed_actions\|apply_action" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance source/hisaf/hisaf/locomotion 2>/dev/null || true

  echo
  echo "===== predictive model path ====="
  grep -RIn "temporal_predictive_transformer\|future_steps\|current_obs_hidden\|future_hidden\|decision_memory\|decision_decoder" \
    source/hisaf/hisaf/learning/models scripts 2>/dev/null || true

  echo
  echo "===== reward/task current stage ====="
  grep -RIn "basic_abs\|compute_basic_abs_reward\|dynamic_obstacle_single_pass\|spawn_y_margin\|exit_y_margin\|reward_profile" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "===== possible fallback/errors in logs ====="
  grep -RIn "failed to load RSL-RL\|fallback\|JointPDStand\|Loaded Go2 RSL-RL\|locomotion adapter loaded\|LOCO_DEBUG\|Traceback\|RuntimeError\|Error executing job" \
    tmp logs 2>/dev/null | tail -n 200 || true
} > "$OUT_DIR/diagnostics/critical_grep_summary.txt"

# ------------------------------------------------------------
# 6. Static checks
# ------------------------------------------------------------
{
  echo "===== Python compile ====="
  python -m py_compile \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    source/hisaf/hisaf/learning/models/registry.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py \
    source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py \
    scripts/skrl/train.py \
    scripts/skrl/play.py || true

  echo
  echo "===== Bash syntax ====="
  for f in play.sh train_predictive_mixed_no_stageA.sh play_loco.sh scripts/hisaf/play_hisaf_go2_avoidance.sh; do
    if [ -f "$f" ]; then
      bash -n "$f" && echo "[OK] $f" || echo "[FAIL] $f"
    fi
  done
} > "$OUT_DIR/diagnostics/static_checks.log" 2>&1

# ------------------------------------------------------------
# 7. Indices and git state
# ------------------------------------------------------------
find source scripts -type f \
  \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" 2>/dev/null | sort > "$OUT_DIR/indices/code_files_index.txt"

find . -maxdepth 2 -type f -name "*.sh" -printf "%p | %s bytes\n" 2>/dev/null \
  | sort > "$OUT_DIR/indices/root_scripts_index.txt"

git status --short > "$OUT_DIR/git_state/git_status_short.txt" 2>/dev/null || true
git diff --stat > "$OUT_DIR/git_state/git_diff_stat.txt" 2>/dev/null || true
git diff > "$OUT_DIR/git_state/git_diff.patch" 2>/dev/null || true
git log --oneline -n 100 > "$OUT_DIR/git_state/git_log_oneline.txt" 2>/dev/null || true

# ------------------------------------------------------------
# 8. Final README
# ------------------------------------------------------------
cat > "$OUT_DIR/summary/README.md" <<EOF
# HiSAF Locomotion Debug Code Bundle

Created at: $(date --iso-8601=seconds)

Main question:
- Go2 stands still during latest predictive transformer play.
- Need to inspect whether the path model -> velocity command -> 3ms locomotion prior -> joint action is connected.

Most important files:
- focused_code/go2_avoidance/go2_avoidance_env.py
- focused_code/locomotion/go2_locomotion_adapter.py
- focused_code/scripts/play.sh
- focused_code/scripts/hisaf/play_hisaf_go2_avoidance.sh
- focused_code/models/temporal_predictive_transformer.py
- diagnostics/critical_grep_summary.txt
- diagnostics/static_checks.log
- latest_runs/run_checkpoint_index.txt
- latest_summaries/summary_metrics.md

After upload:
- Check code.
- Return command-line patch.
- Return headless diagnostic .sh script.
- Return visual diagnostic .sh script for server execution.
EOF

# ------------------------------------------------------------
# 9. Pack
# ------------------------------------------------------------
cd /home/dion/tmp
tar -czf "$ARCHIVE" "$(basename "$OUT_DIR")"

echo
echo "============================================================"
echo "[HiSAF] Bundle ready"
ls -lh "$ARCHIVE"
echo "$ARCHIVE"
echo "============================================================"
