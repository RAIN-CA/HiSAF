#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:
    yaml = None


from hisaf.paths import HISAF_ROOT as ROOT

REGISTRY = ROOT / "configs/eval/exp4_model_registry.csv"
REGISTRY_COMPAT = ROOT / "configs/eval/exp4_model_registry_compat.csv"
LABELS_FILE = ROOT / "configs/eval/exp4_model_labels.txt"
MISSING_FILE = ROOT / "configs/eval/exp4_missing_models.txt"
SUMMARY_FILE = ROOT / "configs/eval/exp4_model_registry_summary.md"


CANDIDATES = [
    {
        "label": "final8000",
        "config": "configs/experiments/final_veltoken.yaml",
        "model_type": "temporal_predictive_lstm_vel_token",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt",
            "logs/skrl/hisaf_go2_avoidance_direct/*velhist_predictive_lstm_vel_token*8000*/checkpoints/best_agent.pt",
        ],
        "description": "Full HiSAF velocity-token model trained on scenarios 1-8.",
    },
    {
        "label": "ablation_configurable_full",
        "config": "configs/experiments/ablation_configurable_full.yaml",
        "model_type": "temporal_predictive_lstm_configurable",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/*ablation_configurable_full*8000*/checkpoints/best_agent.pt",
        ],
        "description": "Configurable implementation with velocity token, time embedding, future rollout, and transformer decoder enabled.",
    },
    {
        "label": "ablation_no_velocity_token",
        "config": "configs/experiments/ablation_no_velocity_token.yaml",
        "model_type": "temporal_predictive_lstm_configurable",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_velocity_token_8000/checkpoints/best_agent.pt",
        ],
        "description": "Ablation without velocity token / velocity fusion.",
    },
    {
        "label": "ablation_no_future_rollout",
        "config": "configs/experiments/ablation_no_future_rollout.yaml",
        "model_type": "temporal_predictive_lstm_configurable",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_future_rollout*8000*/checkpoints/best_agent.pt",
        ],
        "description": "Ablation without latent future rollout.",
    },
    {
        "label": "ablation_no_goal_cross_attn_decoder",
        "config": "configs/experiments/ablation_no_goal_cross_attn_decoder.yaml",
        "model_type": "temporal_predictive_lstm_configurable",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_goal_cross_attn_decoder*8000*/checkpoints/best_agent.pt",
        ],
        "description": "Ablation replacing goal-query cross-attention decoding with a goal-agnostic state-summary query.",
    },
    {
        "label": "ablation_no_velocity_token_no_future_rollout",
        "config": "configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml",
        "model_type": "temporal_predictive_lstm_configurable",
        "patterns": [
            "logs/skrl/hisaf_go2_avoidance_direct/*ablation_no_velocity_token_no_future_rollout*8000*/checkpoints/best_agent.pt",
        ],
        "description": "Reactive-avoidance proxy: velocity token and latent future rollout both disabled jointly.",
    },
]


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return data if isinstance(data, dict) else {}


def get_nested(data: dict[str, Any], key_path: str, default: Any = "") -> Any:
    cur: Any = data
    for key in key_path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def newest_checkpoint(patterns: list[str]) -> Path | None:
    hits: list[Path] = []
    for pattern in patterns:
        hits.extend(Path(x) for x in glob.glob(str(ROOT / pattern)))
    hits = [p for p in hits if p.is_file() and "_seed" not in p.as_posix()]
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(path)


def main() -> None:
    rows = []
    missing = []

    for item in CANDIDATES:
        cfg_path = ROOT / item["config"]
        cfg = load_yaml(cfg_path)
        model_type = str(get_nested(cfg, "model.type", item["model_type"]) or item["model_type"])
        checkpoint = newest_checkpoint(item["patterns"])

        if checkpoint is None:
            missing.append({
                "label": item["label"],
                "model_type": model_type,
                "train_config": item["config"],
                "description": item["description"],
            })
            continue

        rows.append({
            "label": item["label"],
            "checkpoint": rel(checkpoint),
            "train_config": item["config"],
            "model_type": model_type,
            "description": item["description"],
        })

    if not rows:
        raise SystemExit("[ERROR] no Exp4 checkpoints found")

    with REGISTRY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "checkpoint", "train_config", "model_type", "description"])
        writer.writeheader()
        writer.writerows(rows)

    # cached_eval_suite.py currently expects label/checkpoint/train_config/description.
    with REGISTRY_COMPAT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "checkpoint", "train_config", "description"])
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "label": r["label"],
                "checkpoint": r["checkpoint"],
                "train_config": r["train_config"],
                "description": r["description"],
            })

    labels = [r["label"] for r in rows]
    LABELS_FILE.write_text(",".join(labels) + "\n", encoding="utf-8")

    MISSING_FILE.write_text(
        "\n".join(f"{m['label']},{m['model_type']},{m['train_config']}" for m in missing) + ("\n" if missing else ""),
        encoding="utf-8",
    )

    lines = [
        "# Exp4 model registry",
        "",
        "## Available models",
        "",
        "| label | model_type | checkpoint | train_config |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {r['model_type']} | {r['checkpoint']} | {r['train_config']} |")

    lines += [
        "",
        "## Missing models",
        "",
        "| label | model_type | train_config |",
        "|---|---|---|",
    ]
    for m in missing:
        lines.append(f"| {m['label']} | {m['model_type']} | {m['train_config']} |")

    SUMMARY_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] wrote", REGISTRY)
    print("[OK] wrote", REGISTRY_COMPAT)
    print("[OK] wrote", LABELS_FILE)
    print("[OK] wrote", MISSING_FILE)
    print("[OK] wrote", SUMMARY_FILE)
    print("[OK] available labels:", ",".join(labels))
    if missing:
        print("[WARN] missing labels:", ",".join(m["label"] for m in missing))


if __name__ == "__main__":
    main()
