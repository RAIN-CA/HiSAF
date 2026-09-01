from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import hisaf.tasks  # noqa: F401

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from hisaf.learning.hisaf_transformer_model import HiSAFTransformerSharedModel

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
print("radar_bev_history_len:", uenv.radar_bev_history_len)
print("radar_bev_history_interval_s:", uenv.cfg.radar_bev_history_interval_s)
print("radar_bev_history_interval_steps:", uenv.radar_bev_history_interval_steps)
print("radar_bev_history_buffer_size:", uenv.radar_bev_history_buffer_size)
print("expected_obs_dim:", int(uenv.cfg.radar_bev_history_len) * 256 + 2)

model = HiSAFTransformerSharedModel(
    observation_space=env.observation_space["policy"] if isinstance(env.observation_space, dict) else env.observation_space,
    action_space=env.action_space,
    device=uenv.device,
).to(uenv.device)

with torch.no_grad():
    out, log_std, _ = model.compute({"states": obs["policy"]}, role="policy")
    val, _ = model.compute({"states": obs["policy"]}, role="value")

print("model.history_len:", model.history_len)
print("model.d_model:", model.d_model)
print("model.nhead:", model.nhead)
print("model.num_layers:", model.num_layers)
print("policy_out.shape:", tuple(out.shape))
print("log_std.shape:", tuple(log_std.shape))
print("value.shape:", tuple(val.shape))

env.close()
simulation_app.close()
