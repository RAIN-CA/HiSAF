from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import hisaf.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

for scenario in [1, 2]:
    task = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"
    env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = 8
    env_cfg.force_scenario = scenario
    env_cfg.radar_bev_use_multimesh_raycaster = True
    env_cfg.radar_bev_fallback_to_scaffold = False

    env = gym.make(task, cfg=env_cfg)
    obs, _ = env.reset()
    uenv = env.unwrapped

    local_xy = uenv.obstacle_pos_w[:, :2] - uenv.scene.env_origins[:, :2]
    root_local_xy = uenv.robot.data.root_pos_w[:, :2] - uenv.scene.env_origins[:, :2]
    dist = ((local_xy - root_local_xy) ** 2).sum(dim=-1).sqrt()

    print("\nSCENARIO", scenario)
    print("local obstacle xy:", [[round(float(v), 3) for v in row] for row in local_xy.detach().cpu()])
    print("root local xy:", [[round(float(v), 3) for v in row] for row in root_local_xy.detach().cpu()])
    print("radius:", [round(float(v), 3) for v in uenv.obstacle_radius_buf.detach().cpu()])
    print("dist_to_robot:", [round(float(v), 3) for v in dist.detach().cpu()])
    print("active:", uenv.obstacle_active.detach().cpu().tolist())

    env.close()

simulation_app.close()
