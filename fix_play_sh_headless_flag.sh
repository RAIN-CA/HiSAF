#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

cp -av play.sh "tmp/play.sh.bak_headless_flag_$(date +%Y%m%d_%H%M%S)"

python - <<'PY'
from pathlib import Path

p = Path("play.sh")
text = p.read_text()

old = '''# IsaacLab launcher. Keep this path explicit to avoid picking the wrong Python.
exec /isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \\
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \\
  --num_envs "$NUM_ENVS" \\
  --checkpoint "$CHECKPOINT" \\
  --headless="${HEADLESS:-false}" \\
  env.force_scenario="$SCENARIO"
'''

new = '''# IsaacLab launcher. Keep this path explicit to avoid picking the wrong Python.
HEADLESS_ARGS=()
case "${HEADLESS:-false}" in
  1|true|TRUE|yes|YES|on|ON)
    HEADLESS_ARGS+=(--headless)
    ;;
esac

exec /isaac-sim/workplace/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \\
  --task Isaac-HiSAF-Go2-Avoidance-Direct-v0 \\
  --num_envs "$NUM_ENVS" \\
  --checkpoint "$CHECKPOINT" \\
  "${HEADLESS_ARGS[@]}" \\
  env.force_scenario="$SCENARIO"
'''

if old not in text:
    raise RuntimeError("Could not find old --headless block in play.sh")
text = text.replace(old, new)

p.write_text(text)
print("[OK] play.sh headless flag fixed")
PY

bash -n play.sh

tail -n 35 play.sh
