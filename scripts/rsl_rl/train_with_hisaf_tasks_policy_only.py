from __future__ import annotations

import runpy
import sys
import tempfile
from pathlib import Path


ISAACLAB_RSL_DIR = Path("/root/autodl-tmp/workspace/IsaacLab/scripts/reinforcement_learning/rsl_rl")
ISAACLAB_RSL_TRAIN = ISAACLAB_RSL_DIR / "train.py"

if not ISAACLAB_RSL_TRAIN.exists():
    raise FileNotFoundError(ISAACLAB_RSL_TRAIN)

sys.path.insert(0, str(ISAACLAB_RSL_DIR))

src = ISAACLAB_RSL_TRAIN.read_text()

needle = "import isaaclab_tasks  # noqa: F401\n"
inject = (
    "import isaaclab_tasks  # noqa: F401\n"
    "import hisaf  # noqa: F401\n"
    "import hisaf.tasks  # noqa: F401\n"
)

if needle not in src:
    raise RuntimeError("Could not find import isaaclab_tasks line in official RSL-RL train.py")

src = src.replace(needle, inject, 1)

# Important:
# For curriculum transfer, load policy/model weights but reset optimizer state.
# This avoids carrying unstable Adam moments from late-stage 2ms training into 3ms.
replacements = [
    ("runner.load(resume_path)", "runner.load(resume_path, load_optimizer=False)"),
    ("runner.load(resume_path, load_optimizer=True)", "runner.load(resume_path, load_optimizer=False)"),
]

applied = False
for old, new in replacements:
    if old in src:
        src = src.replace(old, new)
        applied = True

if not applied:
    raise RuntimeError(
        "Could not patch runner.load(...). Please inspect official train.py around resume loading."
    )

with tempfile.NamedTemporaryFile("w", suffix="_hisaf_rsl_train_policy_only.py", delete=False) as f:
    f.write(src)
    tmp_path = Path(f.name)

print("[HiSAF] Using policy-only checkpoint loading: runner.load(..., load_optimizer=False)")
runpy.run_path(str(tmp_path), run_name="__main__")
