#!/usr/bin/env python3
"""Seed-aware manifest of key checkpoints -> configs/eval/key_checkpoints.csv (single source of truth)."""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "logs/skrl/hisaf_go2_avoidance_direct"
OUT = ROOT / "configs/eval/key_checkpoints.csv"

# key, suffix_core(含 _8000), model_type, train_config, seeds
MODELS = [
  ("final8000", "velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env",
      "temporal_predictive_lstm_vel_token", "", [42,43,44]),          # 训了 final8000 种子后改成 [42,43,44]
  ("full", "ablation_configurable_full_8000",
      "temporal_predictive_lstm_configurable", "configs/experiments/ablation_configurable_full.yaml", [42,43,44,45,46,47],
      {42: "logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_10-52-01_ppo_torch_ablation_configurable_full_8000"}),
  ("noroll", "ablation_no_future_rollout_8000",
      "temporal_predictive_lstm_configurable", "configs/experiments/ablation_no_future_rollout.yaml", [42,43,44,45,46,47]),
  ("no_velocity_token", "ablation_no_velocity_token_8000",
      "temporal_predictive_lstm_configurable", "configs/experiments/ablation_no_velocity_token.yaml", [42]),
  ("no_goal_decoder", "ablation_no_goal_cross_attn_decoder_8000",
      "temporal_predictive_lstm_configurable", "configs/experiments/ablation_no_goal_cross_attn_decoder.yaml", [42]),
  ("joint", "ablation_no_velocity_token_no_future_rollout_8000",
      "temporal_predictive_lstm_configurable", "configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml", [42]),
]

def find_run(core, seed):
    if not LOG_ROOT.is_dir(): return None, "LOG_ROOT missing"
    cands = []
    for d in LOG_ROOT.iterdir():
        if not d.is_dir() or core not in d.name: continue
        tagged = "_seed" in d.name
        if seed == 42 and tagged: continue
        if seed != 42 and f"_seed{seed}" not in d.name: continue
        cands.append(d)
    if not cands: return None, "no match (未训?)"
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    ck = cands[0] / "checkpoints" / "best_agent.pt"
    note = "OK" if ck.exists() else "run found but best_agent.pt MISSING"
    if len(cands) > 1: note += f"; {len(cands)} matches->newest"
    return (ck if ck.exists() else None), note

rows = []
for entry in MODELS:
    key, core, mtype, cfg, seeds = entry[:5]
    overrides = entry[5] if len(entry) > 5 else {}
    for seed in seeds:
        logical = key if seed == 42 else f"{key}_seed{seed}"
        if seed in overrides:
            d = ROOT / overrides[seed]
            ck = d / "checkpoints" / "best_agent.pt"
            note = "OK (pinned)" if ck.exists() else "PINNED path missing!"
            ck = ck if ck.exists() else None
        else:
            ck, note = find_run(core, seed)
        src = str(ck.relative_to(ROOT)) if ck else ""
        _copy = Path("checkpoints/key") / logical / "best_agent.pt"
        if (ROOT / _copy).is_file():
            manifest_ck = _copy.as_posix(); note = note + "; via copy"
        else:
            manifest_ck = src
        rows.append({"key": logical, "checkpoint": manifest_ck, "source_run": src,
                     "model_type": mtype, "train_config": cfg, "seed": seed, "status": note})

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key","checkpoint","source_run","model_type","train_config","seed","status"])
    w.writeheader(); w.writerows(rows)
print(f"[key_checkpoints] wrote {OUT}\n")
print(f"{'key':<22}{'seed':>5}  {'status':<34}checkpoint")
for r in rows:
    print(f"{r['key']:<22}{r['seed']:>5}  {r['status']:<34}{r['checkpoint'] or '-'}")
miss = [r['key'] for r in rows if not r['checkpoint']]
if miss: print("\n[warn] 缺 checkpoint:", ", ".join(miss))
