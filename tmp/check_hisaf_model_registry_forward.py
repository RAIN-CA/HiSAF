from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import hisaf.tasks  # noqa: F401

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from hisaf.learning.models.registry import make_hisaf_model

task = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"

env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
env_cfg.scene.num_envs = 4
env_cfg.force_scenario = 3
env_cfg.radar_bev_use_multimesh_raycaster = True
env_cfg.radar_bev_fallback_to_scaffold = False

env = gym.make(task, cfg=env_cfg)
obs, _ = env.reset()
uenv = env.unwrapped

print("obs['policy'].shape:", tuple(obs["policy"].shape))
print("cfg.observation_space:", uenv.cfg.observation_space)
print("history_len:", uenv.radar_bev_history_len)

for model_type in ["gru", "lstm", "temporal_transformer", "transformer_spatial"]:
    print("\nMODEL_TYPE:", model_type)
    model = make_hisaf_model(
        observation_space=env.observation_space["policy"] if isinstance(env.observation_space, dict) else env.observation_space,
        action_space=env.action_space,
        device=uenv.device,
        model_type=model_type,
    ).to(uenv.device)

    with torch.no_grad():
        pi, log_std, _ = model.compute({"states": obs["policy"]}, role="policy")
        val, _ = model.compute({"states": obs["policy"]}, role="value")

    n_params = sum(p.numel() for p in model.parameters())
    print("class:", model.__class__.__name__)
    print("params:", n_params)
    print("policy:", tuple(pi.shape), "log_std:", tuple(log_std.shape), "value:", tuple(val.shape))

env.close()
simulation_app.close()
