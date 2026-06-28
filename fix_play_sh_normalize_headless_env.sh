#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

cp -av play.sh "tmp/play.sh.bak_normalize_headless_env_$(date +%Y%m%d_%H%M%S)"

python - <<'PY'
from pathlib import Path

p = Path("play.sh")
text = p.read_text()

old = '''# IsaacLab launcher. Keep this path explicit to avoid picking the wrong Python.
HEADLESS_ARGS=()
case "${HEADLESS:-false}" in
  1|true|TRUE|yes|YES|on|ON)
    HEADLESS_ARGS+=(--headless)
    ;;
esac
'''

new = '''# IsaacLab launcher. Keep this path explicit to avoid picking the wrong Python.
#
# IsaacLab AppLauncher reads the HEADLESS environment variable and expects it
# to be an integer string, not "true"/"false". Normalize it here so users can
# still call:
#   HEADLESS=true bash play.sh
HEADLESS_ARGS=()
case "${HEADLESS:-0}" in
  1|true|TRUE|yes|YES|on|ON)
    export HEADLESS=1
    HEADLESS_ARGS+=(--headless)
    ;;
  0|false|FALSE|no|NO|off|OFF|"")
    export HEADLESS=0
    ;;
  *)
    echo "[HiSAF][WARN] Unknown HEADLESS=${HEADLESS}; normalizing to 0"
    export HEADLESS=0
    ;;
esac
'''

if old not in text:
    raise RuntimeError("Could not find HEADLESS_ARGS block in play.sh")
text = text.replace(old, new)
p.write_text(text)
print("[OK] play.sh now normalizes HEADLESS env to 0/1")
PY

bash -n play.sh

grep -n "HEADLESS" play.sh | head -n 60
