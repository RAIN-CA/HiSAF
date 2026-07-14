#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML must be a dict: {path}")
    return data


def set_nested(d: dict[str, Any], keys: list[str], value: Any) -> None:
    cur = d
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-config", default="configs/hparams/hparam_temporal_h1.yaml")
    parser.add_argument("--sweep-name", default=None)
    parser.add_argument("--history-lens", nargs="*", type=int, default=None)
    parser.add_argument("--future-steps", nargs="*", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sweep_cfg_path = (ROOT / args.sweep_config).resolve()
    sweep_cfg = load_yaml(sweep_cfg_path)

    sweep_name = args.sweep_name or sweep_cfg["sweep"]["name"]
    base_config = (ROOT / sweep_cfg["sweep"]["base_config"]).resolve()
    base = load_yaml(base_config)

    history_lens = args.history_lens or list(sweep_cfg["grid"]["history_len"])
    future_steps_list = args.future_steps or list(sweep_cfg["grid"]["future_steps"])

    fixed = sweep_cfg.get("fixed", {}) or {}
    d_model = int(fixed.get("d_model", 128))
    nhead = int(fixed.get("nhead", 4))
    goal_embed_dim = int(fixed.get("goal_embed_dim", 64))
    head_hidden_dim = int(fixed.get("head_hidden_dim", 192))
    num_envs = int(args.num_envs or fixed.get("num_envs", 2048))
    max_iterations = int(args.max_iterations or fixed.get("max_iterations", 8000))
    reward_profile = str(fixed.get("reward_profile", "basic_abs"))
    scenarios = fixed.get("scenarios", [1, 2, 3, 4, 5, 6, 7, 8])

    out_dir = ROOT / "outputs" / "hparam_sweeps" / sweep_name
    config_dir = out_dir / "configs"
    manifest_path = out_dir / "manifest.csv"
    meta_path = out_dir / "sweep_meta.json"

    if not args.dry_run:
        config_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 0

    for history_len, future_steps in itertools.product(history_lens, future_steps_list):
        idx += 1
        cfg = copy.deepcopy(base)

        run_name = f"{sweep_name}_h{history_len}_f{future_steps}_d{d_model}_it{max_iterations}_env{num_envs}"

        set_nested(cfg, ["experiment", "name"], run_name)
        set_nested(cfg, ["experiment", "suffix"], run_name)

        set_nested(cfg, ["task", "id"], "Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0")
        set_nested(cfg, ["task", "scenarios"], scenarios)
        set_nested(cfg, ["task", "balanced_scenarios"], True)
        set_nested(cfg, ["task", "radar_bev_history_len"], int(history_len))

        set_nested(cfg, ["model", "type"], "temporal_predictive_lstm_configurable")
        set_nested(cfg, ["model", "history_len"], int(history_len))
        set_nested(cfg, ["model", "future_steps"], int(future_steps))
        set_nested(cfg, ["model", "velocity_dim"], 3)
        set_nested(cfg, ["model", "use_velocity_token"], True)
        set_nested(cfg, ["model", "velocity_fusion"], "add")
        set_nested(cfg, ["model", "use_time_embedding"], True)
        set_nested(cfg, ["model", "use_future_rollout"], bool(future_steps > 0))
        set_nested(cfg, ["model", "use_transformer_decoder"], True)
        set_nested(cfg, ["model", "use_goal_cross_attn_decoder"], True)
        set_nested(cfg, ["model", "d_model"], d_model)
        set_nested(cfg, ["model", "nhead"], nhead)
        set_nested(cfg, ["model", "goal_embed_dim"], goal_embed_dim)
        set_nested(cfg, ["model", "head_hidden_dim"], head_hidden_dim)

        set_nested(cfg, ["reward", "profile"], reward_profile)

        set_nested(cfg, ["training", "num_envs"], num_envs)
        set_nested(cfg, ["training", "max_iterations"], max_iterations)
        set_nested(cfg, ["training", "metrics_csv"], True)
        set_nested(cfg, ["training", "reward_env_csv"], True)

        set_nested(cfg, ["eval", "num_envs"], 512)
        set_nested(cfg, ["eval", "steps"], 1000)
        set_nested(cfg, ["eval", "scenarios"], scenarios)
        set_nested(cfg, ["eval", "seed"], 42)

        config_path = config_dir / f"{run_name}.yaml"

        if not args.dry_run:
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

        rows.append(
            {
                "index": idx,
                "run_name": run_name,
                "config_path": str(config_path.relative_to(ROOT)),
                "history_len": history_len,
                "future_steps": future_steps,
                "d_model": d_model,
                "num_envs": num_envs,
                "max_iterations": max_iterations,
                "status": "pending",
            }
        )

    if not args.dry_run:
        with manifest_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        meta = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "sweep_name": sweep_name,
            "base_config": str(base_config.relative_to(ROOT)),
            "sweep_config": str(sweep_cfg_path.relative_to(ROOT)),
            "history_lens": history_lens,
            "future_steps": future_steps_list,
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "num_runs": len(rows),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("============================================================")
    print("[OK] generated hparam sweep configs")
    print("sweep_name:", sweep_name)
    print("output_dir:", out_dir)
    print("manifest:", manifest_path)
    print("num_runs:", len(rows))
    print("============================================================")
    for row in rows:
        print(row["index"], row["run_name"], row["config_path"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
