from isaaclab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default="")
parser.add_argument("--scenario", type=int, default=3)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--print_every", type=int, default=50)
parser.add_argument("--mode", type=str, default="policy", choices=["policy", "fixed_forward"])
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import os
import math
import gymnasium as gym
import torch

import hisaf.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"


def _safe_float(x):
    try:
        return float(x.detach().cpu())
    except Exception:
        return float(x)


def _round_list(x, n=3):
    if torch.is_tensor(x):
        x = x.detach().cpu().tolist()
    return [round(float(v), n) for v in x]


def make_env():
    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.force_scenario = args.scenario
    env_cfg.radar_bev_use_multimesh_raycaster = True
    env_cfg.radar_bev_fallback_to_scaffold = False
    env_cfg.debug_print = False
    if args.seed is not None:
        env_cfg.seed = args.seed
    env = gym.make(TASK, cfg=env_cfg)
    return env


def load_skrl_agent(env, checkpoint):
    # Import local play/train utilities indirectly by reproducing the already patched play path.
    # This follows the same project play.py mechanism so Transformer checkpoints are supported.
    from skrl.utils.runner.torch import Runner
    import yaml
    from pathlib import Path

    # Ensure transformer model patch is enabled in project code.
    os.environ["HISAF_USE_TRANSFORMER_MODEL"] = "1"

    agent_cfg_path = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/agents/skrl_ppo_cfg.yaml")
    with agent_cfg_path.open("r") as f:
        agent_cfg = yaml.safe_load(f)

    # Match project scripts/skrl/play.py behavior as much as possible.
    # The current project train/play code patches Runner when HISAF_USE_TRANSFORMER_MODEL=1.
    # Importing scripts.skrl.play is not safe because it launches Hydra main, so we patch via train module helpers if present.
    try:
        import importlib.util
        train_path = Path("scripts/skrl/train.py").resolve()
        spec = importlib.util.spec_from_file_location("hisaf_local_train_patch", str(train_path))
        train_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_mod)
        if hasattr(train_mod, "_install_hisaf_transformer_runner_patch"):
            train_mod._install_hisaf_transformer_runner_patch()
            print("[DEBUG] installed transformer runner patch from scripts/skrl/train.py")
        elif hasattr(train_mod, "_install_hisaf_transformer_model_patch"):
            train_mod._install_hisaf_transformer_model_patch()
            print("[DEBUG] installed transformer model patch from scripts/skrl/train.py")
        else:
            print("[WARN] no known transformer patch function found in train.py")
    except Exception as e:
        print("[WARN] could not import/install train.py transformer patch:", repr(e))

    runner = Runner(env, agent_cfg)
    agent = runner.agent
    agent.init(trainer_cfg=None)
    agent.set_running_mode("eval")
    agent.load(checkpoint)
    print("[DEBUG] loaded checkpoint:", checkpoint)
    return agent


env = make_env()
obs, _ = env.reset()
uenv = env.unwrapped
device = uenv.device

print("=" * 100)
print("[HiSAF DEBUG] Policy behavior / circling inspection")
print("=" * 100)
print("TASK:", TASK)
print("mode:", args.mode)
print("checkpoint:", args.checkpoint)
print("scenario:", args.scenario)
print("num_envs:", uenv.num_envs)
print("steps:", args.steps)
print("print_every:", args.print_every)
print("seed:", args.seed)
print("-" * 100)
print("cfg.observation_space:", uenv.cfg.observation_space)
print("cfg.action_space:", uenv.cfg.action_space)
print("cfg.episode_length_s:", uenv.cfg.episode_length_s)
print("cfg.decimation:", uenv.cfg.decimation)
print("cfg.sim.dt:", uenv.cfg.sim.dt)
print("env_dt:", uenv.cfg.decimation * uenv.cfg.sim.dt)
print("cfg.goal_x:", uenv.cfg.goal_x)
print("cfg.road_length:", uenv.cfg.road_length)
print("cfg.reached_goal_radius:", getattr(uenv.cfg, "reached_goal_radius", None))
print("cfg.goal_stop_radius:", getattr(uenv.cfg, "goal_stop_radius", None))
print("cfg.base_command_vx:", uenv.cfg.base_command_vx)
print("cfg.max_command_vx:", uenv.cfg.max_command_vx)
print("cfg.max_command_wz:", uenv.cfg.max_command_wz)
print("cfg.command_smoothing_alpha:", uenv.cfg.command_smoothing_alpha)
print("cfg.direction_num_classes:", uenv.cfg.direction_num_classes)
print("cfg.yaw_num_classes:", uenv.cfg.yaw_num_classes)
print("cfg.stop_direction_id:", getattr(uenv.cfg, "stop_direction_id", "<NOT FOUND>"))
for name in [
    "reward_progress_weight",
    "reward_goal_distance_delta_weight",
    "reward_goal_distance_weight",
    "reward_reached_goal_weight",
    "reward_goal_stop_weight",
    "reward_stop_penalty",
    "reward_dynamic_stop_weight",
    "reward_idle_weight",
    "reward_no_progress_weight",
    "reward_time_penalty",
    "reward_time_progressive_weight",
    "reward_heading_alignment_weight",
    "reward_heading_error_weight",
    "reward_action_rate_weight",
    "reward_direction_switch_weight",
    "reward_yaw_switch_weight",
    "reward_command_delta_weight",
    "reward_collision_weight",
    "reward_proximity_weight",
    "reward_too_close_weight",
]:
    print(f"cfg.{name}:", getattr(uenv.cfg, name, "<NOT FOUND>"))
print("=" * 100)

agent = None
if args.mode == "policy":
    if not args.checkpoint:
        raise RuntimeError("--checkpoint is required in policy mode")
    agent = load_skrl_agent(env, args.checkpoint)

# Fixed action: forward direction + neutral yaw.
fixed_actions = torch.zeros((uenv.num_envs, uenv.cfg.action_space), device=device)
fixed_actions[:, 0] = 3.0
neutral_yaw = int(uenv.cfg.yaw_num_classes) // 2
fixed_actions[:, int(uenv.cfg.direction_num_classes) + neutral_yaw] = 3.0

direction_counts = torch.zeros(int(uenv.cfg.direction_num_classes), dtype=torch.long)
yaw_counts = torch.zeros(int(uenv.cfg.yaw_num_classes), dtype=torch.long)

sum_abs_wz = 0.0
sum_abs_vx = 0.0
sum_abs_vy = 0.0
sum_root_speed = 0.0
sum_goal_delta = 0.0
sum_reward = 0.0
sum_dir_switch = 0.0
sum_yaw_switch = 0.0
sum_cmd_delta = 0.0
num_samples = 0

prev_goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - uenv.robot.data.root_pos_w[:, :2], dim=-1)

def print_snapshot(step, rew=None, terminated=None, truncated=None):
    env_id = 0
    root = uenv.robot.data.root_pos_w
    root_vel = uenv.robot.data.root_lin_vel_w
    goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - root[:, :2], dim=-1)

    if hasattr(uenv, "locomotion_command"):
        cmd = uenv.locomotion_command[env_id]
    elif hasattr(uenv, "locomotion_command_w"):
        cmd = uenv.locomotion_command_w[env_id]
    else:
        cmd = torch.zeros(3, device=device)

    obstacle_active = bool(uenv.obstacle_active[env_id].detach().cpu().item()) if hasattr(uenv, "obstacle_active") else None
    obstacle_pos_local = uenv.obstacle_pos_w[env_id, :2] - uenv.scene.env_origins[env_id, :2]
    root_local = root[env_id, :2] - uenv.scene.env_origins[env_id, :2]
    goal_local = uenv.goal_pos_w[env_id, :2] - uenv.scene.env_origins[env_id, :2]
    obstacle_dist = torch.norm(uenv.obstacle_pos_w[env_id, :2] - root[env_id, :2]).item()

    print("\n" + "-" * 100)
    print("step:", step)
    print("root_local_xy:", _round_list(root_local))
    print("root_z:", round(_safe_float(root[env_id, 2]), 3))
    print("root_vel:", _round_list(root_vel[env_id]))
    print("root_speed_xy:", round(_safe_float(torch.norm(root_vel[env_id, :2])), 3))
    print("goal_local_xy:", _round_list(goal_local))
    print("goal_dist:", round(_safe_float(goal_dist[env_id]), 3))
    print("selected_direction_id:", int(uenv.selected_direction_ids[env_id].detach().cpu()))
    print("selected_yaw_id:", int(uenv.selected_yaw_ids[env_id].detach().cpu()))
    print("locomotion_cmd:", _round_list(cmd))
    print("abs_wz:", round(abs(_safe_float(cmd[2])), 3))
    print("obstacle_active:", obstacle_active)
    print("obstacle_local_xy:", _round_list(obstacle_pos_local))
    print("obstacle_vel:", _round_list(uenv.obstacle_vel_w[env_id]))
    if hasattr(uenv, "obstacle_radius_buf"):
        print("obstacle_radius:", round(_safe_float(uenv.obstacle_radius_buf[env_id]), 3))
    print("dist_robot_obstacle:", round(float(obstacle_dist), 3))
    if hasattr(uenv, "raw_direction_switch_penalty"):
        print("smooth_penalty_dir_switch:", round(_safe_float(uenv.raw_direction_switch_penalty[env_id]), 3))
        print("smooth_penalty_yaw_switch:", round(_safe_float(uenv.raw_yaw_switch_penalty[env_id]), 3))
        print("smooth_penalty_cmd_delta:", round(_safe_float(uenv.command_delta_penalty[env_id]), 3))
    if hasattr(uenv, "prev_goal_dist"):
        print("prev_goal_dist_env0:", round(_safe_float(uenv.prev_goal_dist[env_id]), 3))
    if rew is not None:
        print("reward:", round(_safe_float(rew[env_id]), 3))
    if terminated is not None:
        print("terminated:", bool(terminated[env_id].detach().cpu()))
        print("truncated:", bool(truncated[env_id].detach().cpu()))
    for buf_name in ["collision_buf", "out_of_road_buf", "reached_goal_buf", "fall_down_buf", "time_out_buf"]:
        if hasattr(uenv, buf_name):
            print(f"{buf_name}:", bool(getattr(uenv, buf_name)[env_id].detach().cpu()))


print_snapshot(0)

with torch.no_grad():
    for step in range(1, args.steps + 1):
        if args.mode == "fixed_forward":
            actions = fixed_actions
        else:
            states = obs["policy"]
            # skrl expects {"states": states} and returns action tuple.
            out = agent.act({"states": states}, timestep=step, timesteps=args.steps)
            actions = out[0] if isinstance(out, tuple) else out
            if isinstance(actions, (list, tuple)):
                actions = actions[0]

        obs, rew, terminated, truncated, info = env.step(actions)

        # Metrics after env.step because selected ids/cmd are updated there.
        dir_ids = uenv.selected_direction_ids.detach().cpu()
        yaw_ids = uenv.selected_yaw_ids.detach().cpu()
        for i in range(len(dir_ids)):
            if 0 <= int(dir_ids[i]) < len(direction_counts):
                direction_counts[int(dir_ids[i])] += 1
            if 0 <= int(yaw_ids[i]) < len(yaw_counts):
                yaw_counts[int(yaw_ids[i])] += 1

        root_vel = uenv.robot.data.root_lin_vel_w
        if hasattr(uenv, "locomotion_command"):
            cmd_all = uenv.locomotion_command
        else:
            cmd_all = uenv.locomotion_command_w

        goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - uenv.robot.data.root_pos_w[:, :2], dim=-1)
        goal_delta = prev_goal_dist - goal_dist
        prev_goal_dist = goal_dist.clone()

        sum_abs_vx += float(cmd_all[:, 0].abs().mean().detach().cpu())
        sum_abs_vy += float(cmd_all[:, 1].abs().mean().detach().cpu())
        sum_abs_wz += float(cmd_all[:, 2].abs().mean().detach().cpu())
        sum_root_speed += float(torch.norm(root_vel[:, :2], dim=-1).mean().detach().cpu())
        sum_goal_delta += float(goal_delta.mean().detach().cpu())
        sum_reward += float(rew.mean().detach().cpu())
        if hasattr(uenv, "raw_direction_switch_penalty"):
            sum_dir_switch += float(uenv.raw_direction_switch_penalty.mean().detach().cpu())
            sum_yaw_switch += float(uenv.raw_yaw_switch_penalty.mean().detach().cpu())
            sum_cmd_delta += float(uenv.command_delta_penalty.mean().detach().cpu())
        num_samples += 1

        if step % args.print_every == 0 or step in [1, 2, 3, 5, 10, 20]:
            print_snapshot(step, rew=rew, terminated=terminated, truncated=truncated)

print("\n" + "=" * 100)
print("[SUMMARY]")
print("=" * 100)
print("mode:", args.mode)
print("scenario:", args.scenario)
print("checkpoint:", args.checkpoint)
print("direction_counts:", direction_counts.tolist())
print("yaw_counts:", yaw_counts.tolist())
print("direction_freq:", [round(x / max(1, int(direction_counts.sum())), 4) for x in direction_counts.tolist()])
print("yaw_freq:", [round(x / max(1, int(yaw_counts.sum())), 4) for x in yaw_counts.tolist()])
print("mean_abs_cmd_vx:", round(sum_abs_vx / max(1, num_samples), 4))
print("mean_abs_cmd_vy:", round(sum_abs_vy / max(1, num_samples), 4))
print("mean_abs_cmd_wz:", round(sum_abs_wz / max(1, num_samples), 4))
print("mean_root_speed_xy:", round(sum_root_speed / max(1, num_samples), 4))
print("mean_goal_delta_per_step:", round(sum_goal_delta / max(1, num_samples), 6))
print("mean_reward:", round(sum_reward / max(1, num_samples), 4))
print("mean_dir_switch:", round(sum_dir_switch / max(1, num_samples), 4))
print("mean_yaw_switch:", round(sum_yaw_switch / max(1, num_samples), 4))
print("mean_cmd_delta:", round(sum_cmd_delta / max(1, num_samples), 4))
print("=" * 100)

env.close()
simulation_app.close()
