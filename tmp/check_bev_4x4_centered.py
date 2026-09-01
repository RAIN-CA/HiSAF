from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import hisaf.tasks  # noqa: F401

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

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
print("radar_bev_grid_size:", uenv.cfg.radar_bev_grid_size)
print("radar_bev_x_min:", uenv.cfg.radar_bev_x_min)
print("radar_bev_x_max:", uenv.cfg.radar_bev_x_max)
print("radar_bev_y_min:", uenv.cfg.radar_bev_y_min)
print("radar_bev_y_max:", uenv.cfg.radar_bev_y_max)
print("radar_bev_history_len:", uenv.radar_bev_history_len)
print("radar_bev_history_interval_steps:", uenv.radar_bev_history_interval_steps)

ray_hits_w = uenv.height_scanner.data.ray_hits_w
print("ray_hits_w.shape:", tuple(ray_hits_w.shape))
print("expected_rays:", int(uenv.cfg.radar_bev_grid_size) ** 2)
print("bev_sum:", uenv.radar_bev_obs.sum(dim=1).detach().cpu().tolist())

env.close()
simulation_app.close()
