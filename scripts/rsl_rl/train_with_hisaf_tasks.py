from __future__ import annotations

import runpy
import sys
import tempfile
from pathlib import Path


ISAACLAB_RSL_DIR = Path("/root/autodl-tmp/workspace/IsaacLab/scripts/reinforcement_learning/rsl_rl")
ISAACLAB_RSL_TRAIN = ISAACLAB_RSL_DIR / "train.py"

if not ISAACLAB_RSL_TRAIN.exists():
    raise FileNotFoundError(ISAACLAB_RSL_TRAIN)

# Official train.py imports sibling cli_args.py as "import cli_args".
# When launched through this wrapper, we must expose the official script dir.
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

with tempfile.NamedTemporaryFile("w", suffix="_hisaf_rsl_train.py", delete=False) as f:
    f.write(src)
    tmp_path = Path(f.name)

runpy.run_path(str(tmp_path), run_name="__main__")
