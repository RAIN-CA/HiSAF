"""HiSAF 项目统一路径配置模块。

从 hisaf_paths.env 读取 HISAF_ROOT / ISAACLAB_ROOT 等路径,不再要求
各个脚本/环境文件里各自硬编码绝对路径。查找逻辑:

1. 优先读取同名环境变量(export HISAF_ROOT=... 可以覆盖文件里的值)
2. 其次从项目根目录的 hisaf_paths.env 文件读取(从本文件所在目录向上查找)
3. 都找不到则直接抛错,不做静默猜测,避免用错路径却难以察觉

换机器/迁移项目时,只需要修改 hisaf_paths.env 这一个文件,不需要改这里
或任何其他源码。
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_paths_env() -> Path | None:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        candidate = parent / "hisaf_paths.env"
        if candidate.exists():
            return candidate
    return None


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


_ENV_PATH = _find_paths_env()
_FILE_VALUES = _load_env_file(_ENV_PATH) if _ENV_PATH is not None else {}


def _resolve(name: str, default: str | None = None) -> str:
    if os.environ.get(name):
        return os.environ[name]
    if _FILE_VALUES.get(name):
        return _FILE_VALUES[name]
    if default is not None:
        return default
    hint = f" (searched: {_ENV_PATH})" if _ENV_PATH is not None else " (hisaf_paths.env not found)"
    raise RuntimeError(
        f"[hisaf.paths] {name} is not set.{hint} "
        f"Define it in hisaf_paths.env at the project root, or export it as an environment variable."
    )


HISAF_ROOT = Path(_resolve("HISAF_ROOT"))
ISAACLAB_ROOT = Path(_resolve("ISAACLAB_ROOT"))

_LOCOMOTION_POLICY_REL = _resolve(
    "LOCOMOTION_POLICY_REL",
    default="third_party/go2_locomotion/hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/checkpoints/best.pt",
)
LOCOMOTION_POLICY_PATH = HISAF_ROOT / _LOCOMOTION_POLICY_REL

ISAACLAB_RSL_DIR = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl"
