#!/usr/bin/env python3
"""CPU-only 形状/前向传播检查：验证 skrl==1.4.3 环境下
HiSAFConfigurablePredictiveLSTMSharedModel 在 H1 sweep 的 9 个
history_len x future_steps 组合下能否正确构建并跑通一次前向传播。"""
import itertools
import os
import sys
import traceback

import numpy as np
import torch
import gymnasium as gym

from hisaf.learning.models.registry import make_hisaf_model

GRID_HISTORY = [6, 12, 18]
GRID_FUTURE = [3, 5, 8]
FIXED = dict(d_model=128, nhead=4, goal_embed_dim=64, head_hidden_dim=192)
ACTION_DIM = 9
GRID_SIZE = 16
GOAL_DIM = 2
VEL_DIM = 3
BATCH = 4

results = []

for history_len, future_steps in itertools.product(GRID_HISTORY, GRID_FUTURE):
    tag = f"h{history_len}_f{future_steps}"
    print("=" * 60)
    print(f"[CHECK] {tag}")
    try:
        os.environ["HISAF_MODEL_TYPE"] = "temporal_predictive_lstm_configurable"
        os.environ["HISAF_MODEL_HISTORY_LEN"] = str(history_len)
        os.environ["HISAF_MODEL_FUTURE_STEPS"] = str(future_steps)
        os.environ["HISAF_MODEL_D_MODEL"] = str(FIXED["d_model"])
        os.environ["HISAF_MODEL_NHEAD"] = str(FIXED["nhead"])
        os.environ["HISAF_MODEL_GOAL_EMBED_DIM"] = str(FIXED["goal_embed_dim"])
        os.environ["HISAF_MODEL_HEAD_HIDDEN_DIM"] = str(FIXED["head_hidden_dim"])
        os.environ["HISAF_MODEL_VELOCITY_DIM"] = str(VEL_DIM)

        obs_dim = history_len * GRID_SIZE * GRID_SIZE + history_len * VEL_DIM + GOAL_DIM
        observation_space = gym.spaces.Box(low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32)
        action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        device = torch.device("cpu")

        model = make_hisaf_model(
            observation_space, action_space, device,
            model_type="temporal_predictive_lstm_configurable",
        )

        states = torch.randn(BATCH, obs_dim)
        inputs = {"states": states}
        policy_out, log_std, _ = model.compute(inputs, role="policy")
        value_out, _ = model.compute(inputs, role="value")

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[OK] obs_dim={obs_dim} policy_out={tuple(policy_out.shape)} "
            f"value_out={tuple(value_out.shape)} params={n_params}"
        )
        results.append((tag, "OK", n_params))
    except Exception as e:
        print(f"[FAIL] {tag}: {e}")
        traceback.print_exc()
        results.append((tag, "FAIL", str(e)))

print("=" * 60)
print("[SUMMARY]")
for tag, status, info in results:
    print(f"{tag}: {status} {info}")

n_fail = sum(1 for _, s, _ in results if s == "FAIL")
sys.exit(1 if n_fail else 0)
