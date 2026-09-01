from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import hisaf.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

task = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"

for scenario in [1, 2, 3]:
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = 8
    env_cfg.force_scenario = scenario
    env_cfg.radar_bev_use_multimesh_raycaster = True
    env_cfg.radar_bev_fallback_to_scaffold = False

    env = gym.make(task, cfg=env_cfg)
    obs, _ = env.reset()
    uenv = env.unwrapped

    root = uenv.robot.data.root_pos_w
    goal = uenv.goal_pos_w
    origins = uenv.scene.env_origins
    obs_pos = uenv.obstacle_pos_w

    root_local = root[:, :2] - origins[:, :2]
    goal_local = goal[:, :2] - origins[:, :2]
    obs_local = obs_pos[:, :2] - origins[:, :2]

    goal_dist = torch.norm(goal[:, :2] - root[:, :2], dim=-1)
    obs_goal_dist = torch.norm(obs_pos[:, :2] - goal[:, :2], dim=-1)
    obs_robot_dist = torch.norm(obs_pos[:, :2] - root[:, :2], dim=-1)

    print("\nSCENARIO", scenario)
    print("episode_length_s:", uenv.cfg.episode_length_s)
    print("road_length:", uenv.cfg.road_length)
    print("goal_x:", uenv.cfg.goal_x)
    print("reached_goal_radius:", uenv.cfg.reached_goal_radius)
    print("obstacle_goal_clearance_radius:", uenv.cfg.obstacle_goal_clearance_radius)
    print("root_local_xy:", [[round(float(v), 3) for v in row] for row in root_local.detach().cpu()])
    print("goal_local_xy:", [[round(float(v), 3) for v in row] for row in goal_local.detach().cpu()])
    print("goal_dist:", [round(float(v), 3) for v in goal_dist.detach().cpu()])
    print("obstacle_active:", uenv.obstacle_active.detach().cpu().tolist())
    print("obstacle_local_xy:", [[round(float(v), 3) for v in row] for row in obs_local.detach().cpu()])
    print("obstacle_radius:", [round(float(v), 3) for v in uenv.obstacle_radius_buf.detach().cpu()])
    print("obs_robot_dist:", [round(float(v), 3) for v in obs_robot_dist.detach().cpu()])
    print("obs_goal_dist:", [round(float(v), 3) for v in obs_goal_dist.detach().cpu()])

    env.close()

simulation_app.close()
