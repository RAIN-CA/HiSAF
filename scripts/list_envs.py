from __future__ import annotations

import os
import gymnasium as gym

# External project tasks must be imported so their gym.register(...) calls run.
import hisaf.tasks  # noqa: F401


def main():
    pattern = os.environ.get("HISAF_LIST_PATTERN", "HiSAF")
    rows = []

    for task_name in sorted(gym.registry.keys()):
        if pattern not in task_name:
            continue

        spec = gym.spec(task_name)
        kwargs = spec.kwargs or {}

        entry_point = str(spec.entry_point)
        env_cfg = str(kwargs.get("env_cfg_entry_point", ""))
        skrl_cfg = str(kwargs.get("skrl_cfg_entry_point", ""))
        rsl_rl_cfg = str(kwargs.get("rsl_rl_cfg_entry_point", ""))

        rows.append((task_name, entry_point, env_cfg, skrl_cfg or rsl_rl_cfg))

    if not rows:
        print(f"No Gymnasium environments matched pattern: {pattern!r}")
        return

    headers = ("Task Name", "Entry Point", "Env Config", "Agent Config")
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    print(sep)
    print("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    print(sep)

    for row in rows:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(row))) + " |")

    print(sep)


if __name__ == "__main__":
    main()
