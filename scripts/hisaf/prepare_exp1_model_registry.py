#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs/eval/stageb_model_registry.csv"
EXP1_LABELS = ROOT / "configs/eval/exp1_model_labels.txt"
EXP1_SUMMARY = ROOT / "configs/eval/exp1_model_registry_summary.md"

FIELDNAMES = ["label", "checkpoint", "train_config", "description"]


def newest_match(patterns: Iterable[str]) -> Path | None:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(ROOT.glob(pattern))
    matches = [p for p in matches if p.is_file() and "_seed" not in p.as_posix()]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


def read_registry() -> list[dict[str, str]]:
    if not REGISTRY.exists():
        return []
    with REGISTRY.open(newline="") as f:
        return list(csv.DictReader(f))


def write_registry(rows: list[dict[str, str]]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    candidates = [
        {
            "label": "final8000",
            "patterns": [
                "logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt",
                "logs/skrl/hisaf_go2_avoidance_direct/*velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env*/checkpoints/best_agent.pt",
            ],
            "train_config": "configs/experiments/final_veltoken.yaml",
            "description": "Final velocity-token HiSAF model trained on scenarios 1-8.",
            "required": True,
        },
        {
            "label": "ablation_configurable_full",
            "patterns": [
                "logs/skrl/hisaf_go2_avoidance_direct/*ablation_configurable_full_8000*/checkpoints/best_agent.pt",
            ],
            "train_config": "configs/experiments/ablation_configurable_full.yaml",
            "description": "Configurable full-model ablation control, if trained.",
            "required": False,
        },
        {
            "label": "ablation_no_velocity_token",
            "patterns": [
                "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_velocity_token_8000*/checkpoints/best_agent.pt",
            ],
            "train_config": "configs/experiments/ablation_no_velocity_token.yaml",
            "description": "Ablation without velocity token, if trained.",
            "required": False,
        },
        {
            "label": "ablation_no_future_rollout",
            "patterns": [
                "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_future_rollout_8000*/checkpoints/best_agent.pt",
            ],
            "train_config": "configs/experiments/ablation_no_future_rollout.yaml",
            "description": "Ablation without future rollout, if trained.",
            "required": False,
        },
    ]

    existing = read_registry()
    managed_labels = {c["label"] for c in candidates}
    rows = [r for r in existing if r.get("label") not in managed_labels]

    found_labels: list[str] = []
    lines: list[str] = [
        "# Exp. 1 model registry summary",
        "",
        "| label | status | checkpoint |",
        "|---|---|---|",
    ]

    missing_required = []

    for candidate in candidates:
        ckpt = newest_match(candidate["patterns"])
        label = str(candidate["label"])
        if ckpt is None:
            status = "MISSING_REQUIRED" if candidate.get("required") else "missing_optional"
            lines.append(f"| {label} | {status} |  |")
            if candidate.get("required"):
                missing_required.append(label)
            continue

        rel = ckpt.relative_to(ROOT)
        rows.append(
            {
                "label": label,
                "checkpoint": str(rel),
                "train_config": str(candidate["train_config"]),
                "description": str(candidate["description"]),
            }
        )
        found_labels.append(label)
        lines.append(f"| {label} | found | `{rel}` |")

    write_registry(rows)

    if missing_required:
        EXP1_SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise SystemExit(f"[ERROR] missing required model labels: {missing_required}")

    EXP1_LABELS.write_text(",".join(found_labels) + "\n", encoding="utf-8")
    EXP1_SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] updated registry:", REGISTRY)
    print("[OK] exp1 labels:", ",".join(found_labels))
    print("[OK] summary:", EXP1_SUMMARY)


if __name__ == "__main__":
    main()
