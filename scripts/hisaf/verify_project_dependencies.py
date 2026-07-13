#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


PROJECT_IMPORTS = [
    ("torch", "torch"),
    ("gymnasium", "gymnasium"),
    ("skrl", "skrl"),
    ("yaml", "PyYAML"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
    ("toml", "toml"),
    ("packaging", "packaging"),
    ("hisaf", "hisaf"),
]

ISAAC_IMPORTS = [
    ("isaaclab", "isaaclab"),
    ("isaaclab_rl", "isaaclab_rl"),
    ("isaaclab_tasks", "isaaclab_tasks"),
    ("isaaclab_assets", "isaaclab_assets"),
]


def try_import(module_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return False, repr(exc)

    version = getattr(mod, "__version__", "")
    if not version:
        version = "<no __version__>"
    return True, str(version)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-isaac", action="store_true", help="Also verify IsaacLab imports.")
    parser.add_argument("--check-env-registry", action="store_true", help="Run scripts/list_envs.py after imports.")
    args = parser.parse_args()

    print("============================================================")
    print("[HiSAF] dependency verification")
    print("============================================================")
    print("python:", sys.executable)
    print("version:", sys.version.replace("\n", " "))
    print("CONDA_DEFAULT_ENV:", os.environ.get("CONDA_DEFAULT_ENV", "<unset>"))
    print("cwd:", Path.cwd())
    print()

    failed = []

    print("Project imports:")
    for module_name, label in PROJECT_IMPORTS:
        ok, info = try_import(module_name)
        mark = "OK" if ok else "FAIL"
        print(f"  [{mark}] {label} ({module_name}) -> {info}")
        if not ok:
            failed.append(module_name)

    if args.check_isaac:
        print()
        print("Isaac imports:")
        for module_name, label in ISAAC_IMPORTS:
            ok, info = try_import(module_name)
            mark = "OK" if ok else "FAIL"
            print(f"  [{mark}] {label} ({module_name}) -> {info}")
            if not ok:
                failed.append(module_name)

    if failed:
        print()
        print("[ERROR] Missing or broken imports:", ", ".join(failed))
        return 1

    if args.check_env_registry:
        print()
        print("============================================================")
        print("[HiSAF] env registry")
        print("============================================================")
        import subprocess

        result = subprocess.run(
            [sys.executable, "scripts/list_envs.py"],
            check=False,
            text=True,
        )
        if result.returncode != 0:
            print("[ERROR] scripts/list_envs.py failed")
            return result.returncode

    print()
    print("[OK] Project dependency verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
