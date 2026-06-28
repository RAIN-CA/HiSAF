#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

# ============================================================
# Config
# ============================================================
SUFFIX="${SUFFIX:-predictive_transformer_5step_mixed_no_stageA_8000iter_1024env}"
MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_transformer}"
BASE_RUN_DIR="logs/skrl/hisaf_go2_avoidance_direct"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="/home/dion/tmp/hisaf_current_experiment_code_review_${STAMP}"
ARCHIVE="${OUT_DIR}.tar.gz"

rm -rf "${OUT_DIR}" "${ARCHIVE}"
mkdir -p "${OUT_DIR}"/{project_code,experiment,model,reward_task,scripts,locomotion_priors,diagnostics,indices,git_state,summary,tensorboard}

echo "============================================================"
echo "[HiSAF] Collect current experiment/code bundle"
echo "MODEL_TYPE=${MODEL_TYPE}"
echo "SUFFIX=${SUFFIX}"
echo "OUT_DIR=${OUT_DIR}"
echo "============================================================"

# ============================================================
# 1. Find latest experiment run
# ============================================================
RUN_DIR="$(find "${BASE_RUN_DIR}" -maxdepth 1 -type d \
  -name "*_ppo_torch_${SUFFIX}" \
  -printf "%T@ %p\n" 2>/dev/null \
  | sort -nr \
  | head -n 1 \
  | cut -d' ' -f2-)"

if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
  echo "[WARN] Could not find exact run for suffix=${SUFFIX}"
  echo "[WARN] Falling back to latest predictive transformer run."
  RUN_DIR="$(find "${BASE_RUN_DIR}" -maxdepth 1 -type d \
    -name "*predictive_transformer*" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-)"
fi

if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
  echo "[ERROR] Could not find predictive transformer run directory."
  echo "Recent runs:"
  find "${BASE_RUN_DIR}" -maxdepth 1 -type d -printf "%T@ %p\n" 2>/dev/null | sort -nr | head -n 20
  exit 1
fi

RUN_NAME="$(basename "${RUN_DIR}")"

cat > "${OUT_DIR}/summary/EXPERIMENT_CONTEXT.txt" <<EOF
HiSAF current experiment/code review bundle.

Created at:
$(date --iso-8601=seconds)

Project root:
/home/dion/workplace/HiSAF/hisaf

Recent experiment:
${RUN_NAME}

Run directory:
${RUN_DIR}

Model type:
${MODEL_TYPE}

Experiment suffix:
${SUFFIX}

Training setup:
- Direct mixed training without Stage A checkpoint.
- NUM_ENVS=1024
- ITERS=8000
- HISAF_ENABLED_SCENARIOS=0,1,2,3
- Model: temporal_predictive_transformer
- Future rollout horizon: 5
- Policy decision hidden state: final rollout hidden state h_5

Important locomotion state:
- 1ms prior exists.
- 2ms prior exists.
- 3ms prior exists and was selected at model_48750, manually play-verified.
EOF

# ============================================================
# 2. Copy focused source code
# ============================================================
echo "[INFO] Copying focused model/reward/task code ..."

mkdir -p "${OUT_DIR}/model/source"
cp -av source/hisaf/hisaf/learning/models "${OUT_DIR}/model/source/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/reward_task/direct"
cp -av source/hisaf/hisaf/tasks/direct/go2_avoidance "${OUT_DIR}/reward_task/direct/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/reward_task/manager_based"
cp -av source/hisaf/hisaf/tasks/manager_based/go2_flat_locomotion_basic "${OUT_DIR}/reward_task/manager_based/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/scripts/root"
cp -av train.sh play.sh play_loco.sh train_predictive_mixed_no_stageA_1024env.sh collect_current_predictive_metrics.sh \
  "${OUT_DIR}/scripts/root/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/scripts/skrl"
cp -av scripts/skrl "${OUT_DIR}/scripts/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/scripts/rsl_rl"
cp -av scripts/rsl_rl "${OUT_DIR}/scripts/" 2>/dev/null || true

mkdir -p "${OUT_DIR}/scripts/hisaf"
cp -av scripts/hisaf "${OUT_DIR}/scripts/" 2>/dev/null || true

# Full light project code snapshot, excluding heavy runtime artifacts.
echo "[INFO] Copying light full project code snapshot ..."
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
  --exclude="*.png" \
  --exclude="*.jpg" \
  --exclude="*.jpeg" \
  --exclude="*.npy" \
  --exclude="*.npz" \
  ./ "${OUT_DIR}/project_code/"

# ============================================================
# 3. Copy recent experiment metadata/logs/checkpoint index
# ============================================================
echo "[INFO] Copying recent experiment metadata/logs ..."

mkdir -p "${OUT_DIR}/experiment/run"
cp -av "${RUN_DIR}/params" "${OUT_DIR}/experiment/run/" 2>/dev/null || true
cp -av "${RUN_DIR}"/*.yaml "${OUT_DIR}/experiment/run/" 2>/dev/null || true
cp -av "${RUN_DIR}"/*.txt "${OUT_DIR}/experiment/run/" 2>/dev/null || true

# Do not copy all checkpoints by default; copy index and best only if it is not too large.
mkdir -p "${OUT_DIR}/experiment/checkpoints"
{
  echo "===== RUN_DIR ====="
  echo "${RUN_DIR}"
  echo
  echo "===== checkpoint files ====="
  find "${RUN_DIR}/checkpoints" -maxdepth 1 -type f \
    -printf "%T@ %p | %s bytes\n" 2>/dev/null | sort -nr
} > "${OUT_DIR}/experiment/checkpoints/checkpoint_index.txt"

if [ -f "${RUN_DIR}/checkpoints/best_agent.pt" ]; then
  BEST_SIZE="$(stat -c%s "${RUN_DIR}/checkpoints/best_agent.pt")"
  echo "${RUN_DIR}/checkpoints/best_agent.pt | ${BEST_SIZE} bytes" > "${OUT_DIR}/experiment/checkpoints/best_agent_pointer.txt"
fi

mkdir -p "${OUT_DIR}/experiment/logs"
cp -av tmp/stage_training_logs/"${SUFFIX}"_*.log "${OUT_DIR}/experiment/logs/" 2>/dev/null || true
cp -av tmp/stage_training_logs/*predictive_transformer*.log "${OUT_DIR}/experiment/logs/" 2>/dev/null || true

# ============================================================
# 4. Locomotion prior metadata
# ============================================================
echo "[INFO] Copying locomotion prior metadata ..."

mkdir -p "${OUT_DIR}/locomotion_priors"
find third_party/go2_locomotion -maxdepth 5 -type f \
  \( -name "README.md" -o -name "train_metadata.txt" -o -name "play_this_prior.sh" \) \
  -exec cp --parents -av {} "${OUT_DIR}/locomotion_priors/" \; 2>/dev/null || true

find third_party/go2_locomotion -maxdepth 5 -type f \
  \( -name "best.pt" -o -name "model_*.pt" \) \
  -printf "%p | %s bytes\n" 2>/dev/null \
  | sort > "${OUT_DIR}/locomotion_priors/checkpoint_index.txt" || true

# ============================================================
# 5. Extract TensorBoard scalar metrics if possible
# ============================================================
echo "[INFO] Extracting TensorBoard scalars ..."

python - <<PY
from pathlib import Path
import csv, json, math

run_dir = Path("${RUN_DIR}")
out_dir = Path("${OUT_DIR}")
tb_dir = out_dir / "tensorboard"
summary_dir = out_dir / "summary"
tb_dir.mkdir(parents=True, exist_ok=True)
summary_dir.mkdir(parents=True, exist_ok=True)

result = {
    "run_dir": str(run_dir),
    "event_files": [],
    "tags": [],
    "latest": {},
    "best": {},
    "notes": [],
}

event_files = sorted(run_dir.rglob("events.out.tfevents.*"))
result["event_files"] = [str(p) for p in event_files]

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except Exception as exc:
    result["notes"].append(f"EventAccumulator unavailable: {exc}")
    (summary_dir / "metrics_summary.json").write_text(json.dumps(result, indent=2))
    (summary_dir / "metrics_summary.md").write_text("# Metrics Summary\\n\\nTensorBoard not available.\\n")
    raise SystemExit(0)

rows = []
tag_values = {}

for event_file in event_files:
    try:
        ea = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            result["tags"].append(tag)
            for e in ea.Scalars(tag):
                v = float(e.value)
                s = int(e.step)
                rows.append({"event_file": str(event_file), "tag": tag, "step": s, "wall_time": float(e.wall_time), "value": v})
                tag_values.setdefault(tag, []).append((s, v))
    except Exception as exc:
        result["notes"].append(f"failed to read {event_file}: {exc}")

result["tags"] = sorted(set(result["tags"]))

with (tb_dir / "scalars_all.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["event_file", "tag", "step", "wall_time", "value"])
    writer.writeheader()
    writer.writerows(rows)

keywords = [
    "reached_goal", "success", "collision", "out_of_road", "outroad", "fall",
    "timeout", "goal_dist", "reward", "return", "loss", "entropy", "kl",
    "episode", "scenario", "termination"
]

interesting_tags = []
for tag in result["tags"]:
    lower = tag.lower()
    if any(k in lower for k in keywords):
        interesting_tags.append(tag)

with (tb_dir / "scalars_interesting.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["tag", "step", "value"])
    writer.writeheader()
    for tag in sorted(set(interesting_tags)):
        for step, value in sorted(tag_values.get(tag, []), key=lambda x: x[0]):
            writer.writerow({"tag": tag, "step": step, "value": value})

for tag, values in tag_values.items():
    if not values:
        continue
    values = sorted(values, key=lambda x: x[0])
    latest_step, latest_value = values[-1]
    result["latest"][tag] = {"step": latest_step, "value": latest_value}
    finite = [(s, v) for s, v in values if math.isfinite(v)]
    if finite:
        lower = tag.lower()
        if any(k in lower for k in ["collision", "out_of_road", "outroad", "fall", "timeout", "loss", "goal_dist"]):
            best_step, best_value = min(finite, key=lambda x: x[1])
        else:
            best_step, best_value = max(finite, key=lambda x: x[1])
        result["best"][tag] = {"step": best_step, "value": best_value}

lines = []
lines.append("# HiSAF Current Experiment Metrics Summary")
lines.append("")
lines.append(f"Run dir: `{run_dir}`")
lines.append(f"Event files: {len(event_files)}")
lines.append("")
lines.append("## Important scalar tags")
if interesting_tags:
    for tag in sorted(set(interesting_tags)):
        latest = result["latest"].get(tag)
        best = result["best"].get(tag)
        if latest:
            line = f"- {tag}: latest step={latest['step']}, value={latest['value']:.6g}"
            if best:
                line += f"; best step={best['step']}, value={best['value']:.6g}"
            lines.append(line)
else:
    lines.append("- No interesting scalar tags matched. See tensorboard/tags.txt.")

(tb_dir / "tags.txt").write_text("\\n".join(result["tags"]) + "\\n")
(summary_dir / "metrics_summary.md").write_text("\\n".join(lines) + "\\n")
(summary_dir / "metrics_summary.json").write_text(json.dumps(result, indent=2))
PY

# ============================================================
# 6. Grep reward/task/model design
# ============================================================
echo "[INFO] Generating design grep summaries ..."

{
  echo "===== Model registry and transformer files ====="
  grep -RIn "predictive_transformer\|temporal_predictive_transformer\|future_steps\|future_frame\|rollout\|Transformer\|decoder\|encoder" \
    source/hisaf/hisaf/learning/models 2>/dev/null || true

  echo
  echo "===== Reward / metrics / termination ====="
  grep -RIn "reward\|Reward\|reached_goal\|collision\|out_of_road\|fall\|timeout\|termination\|done\|reset\|goal_dist" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "===== Scenario / obstacle / road design ====="
  grep -RIn "scenario\|obstacle\|road\|edge\|sdf\|dynamic\|static\|crossing\|left\|right" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance 2>/dev/null || true

  echo
  echo "===== Locomotion prior usage ====="
  grep -RIn "locomotion\|go2_locomotion\|3ms\|2ms\|1ms\|velocity\|prior" \
    source/hisaf/hisaf/tasks/direct/go2_avoidance scripts source/hisaf/hisaf/learning 2>/dev/null || true
} > "${OUT_DIR}/diagnostics/design_grep_summary.txt"

# ============================================================
# 7. Static checks and indices
# ============================================================
echo "[INFO] Running static checks and building indices ..."

{
  echo "===== Python compile focused files ====="
  python -m py_compile \
    source/hisaf/hisaf/learning/models/base.py \
    source/hisaf/hisaf/learning/models/registry.py \
    source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py \
    source/hisaf/hisaf/learning/models/temporal_transformer.py \
    source/hisaf/hisaf/learning/models/temporal_heatmap_crossattn.py \
    source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py \
    scripts/skrl/train.py \
    scripts/skrl/play.py || true

  echo
  echo "===== Bash syntax ====="
  bash -n train.sh || true
  bash -n play.sh || true
  bash -n train_predictive_mixed_no_stageA_1024env.sh || true
} > "${OUT_DIR}/diagnostics/static_checks.log" 2>&1

find source scripts -type f \
  \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.md" \) \
  -printf "%p | %s bytes\n" \
  | sort > "${OUT_DIR}/indices/code_files_index.txt" 2>/dev/null || true

find "${RUN_DIR}" -maxdepth 4 -type f \
  -printf "%p | %s bytes\n" \
  | sort > "${OUT_DIR}/indices/current_run_files_index.txt" 2>/dev/null || true

find tmp/stage_training_logs -type f \
  -name "*predictive_transformer*" \
  -printf "%T@ %p | %s bytes\n" 2>/dev/null \
  | sort -nr > "${OUT_DIR}/indices/predictive_training_logs_index.txt" || true

# ============================================================
# 8. Git state
# ============================================================
git status --short > "${OUT_DIR}/git_state/git_status_short.txt" 2>/dev/null || true
git diff --stat > "${OUT_DIR}/git_state/git_diff_stat.txt" 2>/dev/null || true
git diff > "${OUT_DIR}/git_state/git_diff.patch" 2>/dev/null || true
git log --oneline -n 200 > "${OUT_DIR}/git_state/git_log_oneline.txt" 2>/dev/null || true

# ============================================================
# 9. Human-readable summary
# ============================================================
cat > "${OUT_DIR}/summary/README.md" <<EOF
# HiSAF Current Experiment Code Review Bundle

This bundle is intended for reviewing the latest HiSAF predictive-transformer experiment.

## Latest experiment

- Model type: \`${MODEL_TYPE}\`
- Experiment suffix: \`${SUFFIX}\`
- Run dir: \`${RUN_DIR}\`
- Run name: \`${RUN_NAME}\`

## Important design files

### Model

- \`model/source/models/temporal_predictive_transformer.py\`
- \`model/source/models/temporal_transformer.py\`
- \`model/source/models/temporal_heatmap_crossattn.py\`
- \`model/source/models/registry.py\`
- \`model/source/models/base.py\`

### Reward / task / scenario

- \`reward_task/direct/go2_avoidance/go2_avoidance_env.py\`
- other files under \`reward_task/direct/go2_avoidance/\`

### Locomotion

- \`reward_task/manager_based/go2_flat_locomotion_basic/\`
- \`locomotion_priors/\`

### Scripts

- \`scripts/root/train.sh\`
- \`scripts/root/play.sh\`
- \`scripts/root/train_predictive_mixed_no_stageA_1024env.sh\`
- \`scripts/skrl/\`
- \`scripts/hisaf/\`

## Metrics

- \`summary/metrics_summary.md\`
- \`summary/metrics_summary.json\`
- \`tensorboard/scalars_interesting.csv\`
- \`tensorboard/scalars_all.csv\`

## Diagnostic grep

- \`diagnostics/design_grep_summary.txt\`

EOF

# ============================================================
# 10. Pack
# ============================================================
echo "[INFO] Packing archive ..."
cd /home/dion/tmp
tar -czf "${ARCHIVE}" "$(basename "${OUT_DIR}")"

echo
echo "============================================================"
echo "[HiSAF] Bundle ready"
ls -lh "${ARCHIVE}"
echo "${ARCHIVE}"
echo "============================================================"
echo
echo "Quick summary:"
cat "${OUT_DIR}/summary/metrics_summary.md" 2>/dev/null || true
