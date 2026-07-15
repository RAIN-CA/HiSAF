#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def find_checkpoint_for_run(run_name: str) -> Path | None:
    log_root = ROOT / "logs" / "skrl" / "hisaf_go2_avoidance_direct"
    if not log_root.exists():
        return None

    candidates = sorted(
        log_root.glob(f"*{run_name}*/checkpoints/best_agent.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    candidates = sorted(
        log_root.glob(f"*{run_name}*/checkpoints/agent.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    # skrl periodic checkpoints: agent_<timestep>.pt -> pick the highest timestep
    # (final checkpoint at the end of training) from the most recently modified run dir.
    run_dirs = sorted(
        log_root.glob(f"*{run_name}*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        ckpt_dir = run_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        numbered = []
        for p in ckpt_dir.glob("agent_*.pt"):
            m = re.match(r"agent_(\d+)\.pt$", p.name)
            if m:
                numbered.append((int(m.group(1)), p))
        if numbered:
            numbered.sort(key=lambda t: t[0], reverse=True)
            return numbered[0][1]

    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", default="outputs/hparam_sweeps/hparam_temporal_h1")
    parser.add_argument("--out-registry", default=None)
    parser.add_argument("--out-labels", default=None)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    sweep_dir = (ROOT / args.sweep_dir).resolve()
    manifest_path = sweep_dir / "manifest.csv"
    if not manifest_path.exists():
        raise SystemExit(f"[ERROR] manifest not found: {manifest_path}")

    out_registry = Path(args.out_registry) if args.out_registry else sweep_dir / "eval_registry.csv"
    out_labels = Path(args.out_labels) if args.out_labels else sweep_dir / "eval_labels.txt"
    if not out_registry.is_absolute():
        out_registry = ROOT / out_registry
    if not out_labels.is_absolute():
        out_labels = ROOT / out_labels

    rows = []
    missing = []

    with manifest_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            run_name = row["run_name"]
            config_path = row["config_path"]
            checkpoint = find_checkpoint_for_run(run_name)

            if checkpoint is None:
                missing.append(run_name)
                if not args.allow_missing:
                    continue
                checkpoint_rel = ""
            else:
                checkpoint_rel = str(checkpoint.relative_to(ROOT))

            rows.append(
                {
                    "label": run_name,
                    "checkpoint": checkpoint_rel,
                    "train_config": config_path,
                    "model_type": "temporal_predictive_lstm_configurable",
                    "description": (
                        f"hparam sweep: history_len={row.get('history_len')}, "
                        f"future_steps={row.get('future_steps')}, "
                        f"d_model={row.get('d_model')}"
                    ),
                }
            )

    if missing and not args.allow_missing:
        print("[WARN] missing checkpoints:")
        for name in missing:
            print(" ", name)

    if not rows:
        raise SystemExit("[ERROR] no checkpoint rows found")

    out_registry.parent.mkdir(parents=True, exist_ok=True)
    with out_registry.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label", "checkpoint", "train_config", "model_type", "description"],
        )
        writer.writeheader()
        writer.writerows(rows)

    out_labels.write_text(",".join(row["label"] for row in rows) + "\n", encoding="utf-8")

    print("============================================================")
    print("[OK] hparam eval registry prepared")
    print("sweep_dir:", sweep_dir)
    print("registry:", out_registry)
    print("labels:", out_labels)
    print("num_models:", len(rows))
    print("missing:", len(missing))
    print("============================================================")
    for row in rows:
        print(row["label"], row["checkpoint"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
