#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"
STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/disable_loco_action_clamp_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"

python - <<'PY'
from pathlib import Path
import re

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

# Ensure os imported
if "import os" not in text:
    text = text.replace("import torch", "import os\nimport torch", 1)

# Replace common clamp returns.
patterns = [
    r"return\s+torch\.clamp\(action,\s*-1\.0,\s*1\.0\)",
    r"return\s+action\.clamp\(\s*-1\.0,\s*1\.0\s*\)",
    r"return\s+action\.clamp\(\s*min=-1\.0,\s*max=1\.0\s*\)",
]

replaced = False
for pat in patterns:
    if re.search(pat, text):
        text = re.sub(
            pat,
            '''if os.environ.get("HISAF_LOCO_CLAMP_ACTION", "0") == "1":
            return torch.clamp(action, -1.0, 1.0)
        return action''',
            text,
        )
        replaced = True

# Fallback: replace assignment clamp if it exists.
if not replaced:
    text2 = text.replace(
        "action = torch.clamp(action, -1.0, 1.0)",
        '''if os.environ.get("HISAF_LOCO_CLAMP_ACTION", "0") == "1":
            action = torch.clamp(action, -1.0, 1.0)'''
    )
    if text2 != text:
        text = text2
        replaced = True

if not replaced:
    print("[WARN] Did not find explicit action clamp. Showing relevant lines after patch.")
else:
    print("[OK] action clamp is now controlled by HISAF_LOCO_CLAMP_ACTION, default off")

p.write_text(text)
PY

python -m py_compile "$ADAPTER"

grep -n "HISAF_LOCO_CLAMP_ACTION\|clamp(action\|action.clamp\|return action" "$ADAPTER" | head -n 80

echo "[OK] patch_disable_loco_action_clamp_probe complete"
