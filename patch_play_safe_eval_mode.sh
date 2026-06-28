#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"
PLAY_SH="play.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/play_safe_eval_${STAMP}"
mkdir -p "$BK"

cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"
cp -av "$PLAY_SH" "$BK/play.sh.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

# Insert safe eval command clamp after desired command is computed, before smoothing/holding.
needle = '''        self.locomotion_desired_command_w[:] = target_cmd
'''
insert = '''        self.locomotion_desired_command_w[:] = target_cmd

        # Evaluation-only safety clamp.
        #
        # This is intentionally controlled by env vars and defaults to OFF.
        # It is useful after training to distinguish "high-level strategy is
        # reasonable but too aggressive" from "model is not learning the task".
        if os.environ.get("HISAF_SAFE_EVAL_COMMAND", "0") == "1":
            max_vx = float(os.environ.get("HISAF_SAFE_EVAL_MAX_VX", "2.0"))
            max_vy = float(os.environ.get("HISAF_SAFE_EVAL_MAX_VY", "0.6"))
            max_wz = float(os.environ.get("HISAF_SAFE_EVAL_MAX_WZ", "0.8"))
            self.locomotion_desired_command_w[:, 0].clamp_(-max_vx, max_vx)
            self.locomotion_desired_command_w[:, 1].clamp_(-max_vy, max_vy)
            self.locomotion_desired_command_w[:, 2].clamp_(-max_wz, max_wz)
'''
if needle in text and "HISAF_SAFE_EVAL_COMMAND" not in text:
    text = text.replace(needle, insert, 1)
elif "HISAF_SAFE_EVAL_COMMAND" in text:
    print("[OK] safe eval command clamp already present")
else:
    raise RuntimeError("Could not find locomotion_desired_command_w target assignment")

p.write_text(text)
print("[OK] Direct env safe eval command clamp patched")
PY

# Make play.sh less noisy by default.
python - <<'PY'
from pathlib import Path

p = Path("play.sh")
text = p.read_text()

anchor = '''export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"
'''
replacement = '''export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# Optional safe evaluation mode. Defaults OFF.
export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"
export HISAF_SAFE_EVAL_MAX_VX="${HISAF_SAFE_EVAL_MAX_VX:-2.0}"
export HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}"
export HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.8}"
'''
if anchor in text and "HISAF_SAFE_EVAL_COMMAND" not in text:
    text = text.replace(anchor, replacement, 1)

p.write_text(text)
print("[OK] play.sh safe eval env defaults patched")
PY

python -m py_compile "$ENV_FILE"
bash -n "$PLAY_SH"

grep -n "HISAF_SAFE_EVAL" "$ENV_FILE" "$PLAY_SH"

echo
echo "[OK] safe eval patch complete"
echo "Backup: $BK"
