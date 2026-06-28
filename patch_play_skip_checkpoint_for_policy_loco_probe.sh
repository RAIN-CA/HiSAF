#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

PLAY_FILE="scripts/skrl/play.py"
VIS_SCRIPT="debug_policy_to_loco_velocity_visual.sh"
HEADLESS_SCRIPT="debug_policy_to_loco_velocity_headless.sh"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/skip_checkpoint_policy_loco_probe_${STAMP}"
mkdir -p "$BK"
cp -av "$PLAY_FILE" "$BK/play.py.bak"
cp -av "$VIS_SCRIPT" "$BK/debug_policy_to_loco_velocity_visual.sh.bak" 2>/dev/null || true
cp -av "$HEADLESS_SCRIPT" "$BK/debug_policy_to_loco_velocity_headless.sh.bak" 2>/dev/null || true

echo "============================================================"
echo "[1/3] Patch scripts/skrl/play.py to support HISAF_SKIP_CHECKPOINT_LOAD"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("scripts/skrl/play.py")
text = p.read_text()

if "HISAF_SKIP_CHECKPOINT_LOAD" not in text:
    old = '''    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    runner.agent.set_running_mode("eval")
'''
    new = '''    skip_checkpoint_load = os.environ.get("HISAF_SKIP_CHECKPOINT_LOAD", "0") == "1"
    if skip_checkpoint_load:
        print(f"[HiSAF][WARN] HISAF_SKIP_CHECKPOINT_LOAD=1; skip loading model checkpoint: {resume_path}")
        print("[HiSAF][WARN] Agent weights are random. This is intended only for policy-to-loco command probe.")
    else:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)

    runner.agent.set_running_mode("eval")
'''
    if old not in text:
        raise RuntimeError("Could not find checkpoint load block in scripts/skrl/play.py")
    text = text.replace(old, new)

p.write_text(text)
print("[OK] play.py supports HISAF_SKIP_CHECKPOINT_LOAD")
PY

echo
echo "============================================================"
echo "[2/3] Patch probe scripts to skip old checkpoint"
echo "============================================================"

python - <<'PY'
from pathlib import Path

for name in ["debug_policy_to_loco_velocity_visual.sh", "debug_policy_to_loco_velocity_headless.sh"]:
    p = Path(name)
    if not p.exists():
        continue
    text = p.read_text()

    if "HISAF_SKIP_CHECKPOINT_LOAD=1" not in text:
        text = text.replace(
            "HISAF_STRICT_LOCO_LOAD=1 \\\n",
            "HISAF_STRICT_LOCO_LOAD=1 \\\n"
            "HISAF_SKIP_CHECKPOINT_LOAD=1 \\\n",
        )

    p.write_text(text)
    print(f"[OK] patched {name}")
PY

echo
echo "============================================================"
echo "[3/3] Static checks"
echo "============================================================"

python -m py_compile scripts/skrl/play.py
bash -n debug_policy_to_loco_velocity_visual.sh
bash -n debug_policy_to_loco_velocity_headless.sh

grep -n "HISAF_SKIP_CHECKPOINT_LOAD\\|runner.agent.load" scripts/skrl/play.py
grep -n "HISAF_SKIP_CHECKPOINT_LOAD" debug_policy_to_loco_velocity_visual.sh debug_policy_to_loco_velocity_headless.sh

echo "[OK] skip checkpoint patch complete"
