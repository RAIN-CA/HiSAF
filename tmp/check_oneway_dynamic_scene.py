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
env_cfg.debug_print = False

env = gym.make(task, cfg=env_cfg)
obs, _ = env.reset()
uenv = env.unwrapped

print("INITIAL")
print("num_envs:", uenv.num_envs)
print("scenario_ids:", uenv.scenario_ids.detach().cpu().tolist())
print("obstacle_active:", uenv.obstacle_active.detach().cpu().tolist())
print("spawn_timer:", uenv.obstacle_spawn_timer.detach().cpu().tolist())
print("obstacle_radius:", uenv.obstacle_radius_buf.detach().cpu().tolist())
print("obstacle_pos:", uenv.obstacle_pos_w.detach().cpu().tolist())
print("obstacle_vel:", uenv.obstacle_vel_w.detach().cpu().tolist())
print("root_pos:", uenv.robot.data.root_pos_w.detach().cpu().tolist())

actions = torch.zeros((uenv.num_envs, uenv.cfg.action_space), device=uenv.device)
actions[:, 0] = 3.0
actions[:, 9 + int(uenv.cfg.yaw_num_classes) // 2] = 3.0

snapshots = [0, 25, 50, 100, 150, 200, 300, 400]
for step in range(401):
    obs, rew, terminated, truncated, info = env.step(actions)

    if step in snapshots:
        print("\nSTEP", step)
        print("active:", uenv.obstacle_active.detach().cpu().tolist())
        print("timer:", [round(x, 3) for x in uenv.obstacle_spawn_timer.detach().cpu().tolist()])
        print("pos0:", [round(x, 3) for x in uenv.obstacle_pos_w[0].detach().cpu().tolist()])
        print("vel0:", [round(x, 3) for x in uenv.obstacle_vel_w[0].detach().cpu().tolist()])
        print("radius0:", round(float(uenv.obstacle_radius_buf[0].detach().cpu()), 3))
        print("root0:", [round(x, 3) for x in uenv.robot.data.root_pos_w[0].detach().cpu().tolist()])
        print("bev_sum0:", float(obs["policy"][0, :256].sum().detach().cpu()))
        print("rew0:", float(rew[0].detach().cpu()))

env.close()
simulation_app.close()
