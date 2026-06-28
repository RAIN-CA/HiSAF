#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

PLAY_FILE="scripts/skrl/play.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/force_fix_skip_checkpoint_probe_${STAMP}"
mkdir -p "$BK"
cp -av "$PLAY_FILE" "$BK/play.py.bak"

python - <<'PY'
from pathlib import Path
import re

p = Path("scripts/skrl/play.py")
text = p.read_text()

# Ensure os is imported.
if "import os" not in text:
    text = text.replace("import argparse\n", "import argparse\nimport os\n")

# Remove any previous partial skip patch to avoid nesting mess.
text = re.sub(
    r'\n\s*skip_checkpoint_load = os\.environ\.get\("HISAF_SKIP_CHECKPOINT_LOAD".*?runner\.agent\.set_running_mode\("eval"\)\n',
    '\n',
    text,
    flags=re.S,
)

pattern = re.compile(
    r'(?P<indent>[ \t]*)print\(f"\[INFO\] Loading model checkpoint from: \{resume_path\}"\)\n'
    r'(?P=indent)runner\.agent\.load\(resume_path\)\n'
    r'(?P=indent)runner\.agent\.set_running_mode\("eval"\)',
    flags=re.M,
)

replacement = '''\\g<indent>skip_checkpoint_load = os.environ.get("HISAF_SKIP_CHECKPOINT_LOAD", "0") == "1"
\\g<indent>if skip_checkpoint_load:
\\g<indent>    print(f"[HiSAF][WARN] HISAF_SKIP_CHECKPOINT_LOAD=1; skip loading model checkpoint: {resume_path}")
\\g<indent>    print("[HiSAF][WARN] Agent weights are random. Intended only for policy-to-loco velocity probe.")
\\g<indent>else:
\\g<indent>    print(f"[INFO] Loading model checkpoint from: {resume_path}")
\\g<indent>    runner.agent.load(resume_path)
\\g<indent>runner.agent.set_running_mode("eval")'''

new_text, n = pattern.subn(replacement, text)

if n == 0:
    # Fallback: line-based replacement around runner.agent.load(resume_path).
    lines = text.splitlines()
    out = []
    i = 0
    replaced = False
    while i < len(lines):
        line = lines[i]
        if "print(f\"[INFO] Loading model checkpoint from: {resume_path}\")" in line:
            indent = line[:len(line) - len(line.lstrip())]
            if i + 1 < len(lines) and "runner.agent.load(resume_path)" in lines[i + 1]:
                out.append(f'{indent}skip_checkpoint_load = os.environ.get("HISAF_SKIP_CHECKPOINT_LOAD", "0") == "1"')
                out.append(f'{indent}if skip_checkpoint_load:')
                out.append(f'{indent}    print(f"[HiSAF][WARN] HISAF_SKIP_CHECKPOINT_LOAD=1; skip loading model checkpoint: {{resume_path}}")')
                out.append(f'{indent}    print("[HiSAF][WARN] Agent weights are random. Intended only for policy-to-loco velocity probe.")')
                out.append(f'{indent}else:')
                out.append(f'{indent}    print(f"[INFO] Loading model checkpoint from: {{resume_path}}")')
                out.append(f'{indent}    runner.agent.load(resume_path)')
                i += 2
                replaced = True
                continue
        out.append(line)
        i += 1
    new_text = "\n".join(out) + "\n"

    if not replaced:
        raise RuntimeError("Could not patch checkpoint load block. Please grep runner.agent.load.")

p.write_text(new_text)
print("[OK] patched scripts/skrl/play.py checkpoint skip")
PY

python -m py_compile "$PLAY_FILE"

grep -n -A12 -B4 "HISAF_SKIP_CHECKPOINT_LOAD\|runner.agent.load(resume_path)\|set_running_mode" "$PLAY_FILE"

echo
echo "============================================================"
echo "[HiSAF] Recreate probe scripts with skip checkpoint"
echo "============================================================"

cat > debug_policy_to_loco_velocity_headless.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf
mkdir -p tmp/loco_debug_logs

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_STEPS="${MAX_STEPS:-360}"

# Component action ids:
# vx_id: 0=-2m/s, 1=0, 2=+2m/s
# vy_id: 0=-1m/s, 1=0, 2=+1m/s
# wz_id: 0=-2rad/s, 1=0, 2=+2rad/s
VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/loco_debug_logs/policy_to_loco_vx${VX_ID}_vy${VY_ID}_wz${WZ_ID}_s${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_${STAMP}.log"

HEADLESS=1 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_PLAY_MAX_STEPS="${MAX_STEPS}" \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}" 2>&1 | tee "${LOG}"

echo
echo "============================================================"
echo "[HiSAF] Key policy-to-loco debug lines"
echo "LOG=${LOG}"
echo "============================================================"

grep -n \
  "HISAF_SKIP_CHECKPOINT_LOAD\|HISAF_DEBUG_POLICY_COMMAND\|selected_vx_ids\|selected_vy_ids\|selected_wz_ids\|selected_direction_ids\|selected_yaw_ids\|locomotion_command_mean\|locomotion_command_0\|locomotion_desired_command_0\|locomotion_update_rate\|locomotion_action_absmax\|joint_delta_absmax\|root_lin_vel_b_mean\|adapter failed\|Traceback" \
  "${LOG}" | head -n 360 || true
SH2

chmod +x debug_policy_to_loco_velocity_headless.sh

cat > debug_policy_to_loco_velocity_visual.sh <<'SH2'
#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"

# Component action ids:
# vx_id: 0=-2m/s, 1=0, 2=+2m/s
# vy_id: 0=-1m/s, 1=0, 2=+1m/s
# wz_id: 0=-2rad/s, 1=0, 2=+2rad/s
VX_ID="${VX_ID:-2}"
VY_ID="${VY_ID:-1}"
WZ_ID="${WZ_ID:-1}"

HEADLESS=0 \
HISAF_SKIP_CHECKPOINT_LOAD=1 \
HISAF_STRICT_LOCO_LOAD=1 \
HISAF_FORCE_FORWARD_COMMAND=0 \
HISAF_DEBUG_POLICY_COMMAND=1 \
HISAF_DEBUG_VX_ID="${VX_ID}" \
HISAF_DEBUG_VY_ID="${VY_ID}" \
HISAF_DEBUG_WZ_ID="${WZ_ID}" \
HISAF_DEBUG_LOGIT=10.0 \
HISAF_LOCO_DEBUG=1 \
HISAF_LOCO_DEBUG_EVERY=30 \
HISAF_LOCO_DEBUG_MAX=600 \
bash play.sh "${SCENARIO}" "${NUM_ENVS}"
SH2

chmod +x debug_policy_to_loco_velocity_visual.sh

bash -n debug_policy_to_loco_velocity_headless.sh
bash -n debug_policy_to_loco_velocity_visual.sh

grep -n "HISAF_SKIP_CHECKPOINT_LOAD" debug_policy_to_loco_velocity_headless.sh debug_policy_to_loco_velocity_visual.sh

echo
echo "[OK] force skip-checkpoint probe patch complete"
