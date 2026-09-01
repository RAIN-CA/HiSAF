from isaaclab.app import AppLauncher

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--scenario", type=int, default=0)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--print_every", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import os
import yaml
import gymnasium as gym
import torch

os.environ["HISAF_USE_TRANSFORMER_MODEL"] = "1"

import hisaf.tasks  # noqa: F401
from hisaf.learning.hisaf_transformer_model import HiSAFTransformerSharedModel

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from skrl.utils.runner.torch import Runner


TASK = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"


def install_transformer_runner_patch():
    """Local copy of the project's play.py Transformer patch.

    Do not import scripts/skrl/train.py or play.py here because those files
    create their own AppLauncher at module import time.
    """
    from skrl.utils.runner.torch.runner import Runner as TorchRunner

    if getattr(TorchRunner._generate_models, "_hisaf_transformer_debug_patched", False):
        return

    orig_generate_models = TorchRunner._generate_models

    def make_transformer_for_env(env):
        return HiSAFTransformerSharedModel(
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
        )

    def patched_generate_models(self, env, cfg):
        models = orig_generate_models(self, env, cfg)

        print("[DEBUG] skrl generated model keys:", list(models.keys()) if isinstance(models, dict) else type(models))

        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = make_transformer_for_env(env)
            models["policy"] = model
            models["value"] = model
            print("[DEBUG] using HiSAFTransformerSharedModel for direct policy/value")
            return models

        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]
            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = make_transformer_for_env(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                print("[DEBUG] using HiSAFTransformerSharedModel for nested agent policy/value")
                return models

            raise RuntimeError(f"Unsupported models['agent'] structure: {type(agent_models)}")

        raise RuntimeError(f"Unexpected skrl model structure: {type(models)} {list(models.keys()) if isinstance(models, dict) else ''}")

    patched_generate_models._hisaf_transformer_debug_patched = True
    TorchRunner._generate_models = patched_generate_models
    print("[DEBUG] installed local Transformer Runner patch")


def round_list(x, n=3):
    if torch.is_tensor(x):
        x = x.detach().cpu().tolist()
    return [round(float(v), n) for v in x]


def scalar(x):
    if torch.is_tensor(x):
        return float(x.detach().cpu())
    return float(x)


# ---------------------------------------------------------------------
# Create raw IsaacLab env
# ---------------------------------------------------------------------
env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.force_scenario = args.scenario
env_cfg.radar_bev_use_multimesh_raycaster = True
env_cfg.radar_bev_fallback_to_scaffold = False
env_cfg.debug_print = False
env_cfg.seed = args.seed

raw_env = gym.make(TASK, cfg=env_cfg)
uenv = raw_env.unwrapped

# Wrap for skrl exactly like project play.py
env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")

# ---------------------------------------------------------------------
# Build and load skrl agent
# ---------------------------------------------------------------------
with open("source/hisaf/hisaf/tasks/direct/go2_avoidance/agents/skrl_ppo_cfg.yaml", "r") as f:
    agent_cfg = yaml.safe_load(f)

agent_cfg["trainer"]["close_environment_at_exit"] = False
agent_cfg["agent"]["experiment"]["write_interval"] = 0
agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

install_transformer_runner_patch()
runner = Runner(env, agent_cfg)
runner.agent.load(args.checkpoint)
runner.agent.set_running_mode("eval")

obs, _ = env.reset()

print("=" * 100)
print("[HiSAF POLICY STATS DEBUG]")
print("=" * 100)
print("checkpoint:", args.checkpoint)
print("scenario:", args.scenario)
print("num_envs:", args.num_envs)
print("steps:", args.steps)
print("seed:", args.seed)
print("observation_space:", uenv.cfg.observation_space)
print("action_space:", uenv.cfg.action_space)
print("goal_x:", uenv.cfg.goal_x)
print("reached_goal_radius:", getattr(uenv.cfg, "reached_goal_radius", None))
print("episode_length_s:", uenv.cfg.episode_length_s)
print("env_dt:", uenv.cfg.decimation * uenv.cfg.sim.dt)
print("base_command_vx:", uenv.cfg.base_command_vx)
print("max_command_wz:", uenv.cfg.max_command_wz)
print("command_smoothing_alpha:", uenv.cfg.command_smoothing_alpha)
print("reward_time_progressive_weight:", getattr(uenv.cfg, "reward_time_progressive_weight", "<NOT FOUND>"))
print("reward_direction_switch_weight:", getattr(uenv.cfg, "reward_direction_switch_weight", "<NOT FOUND>"))
print("reward_yaw_switch_weight:", getattr(uenv.cfg, "reward_yaw_switch_weight", "<NOT FOUND>"))
print("reward_command_delta_weight:", getattr(uenv.cfg, "reward_command_delta_weight", "<NOT FOUND>"))
print("reward_heading_alignment_weight:", getattr(uenv.cfg, "reward_heading_alignment_weight", "<NOT FOUND>"))
print("reward_heading_error_weight:", getattr(uenv.cfg, "reward_heading_error_weight", "<NOT FOUND>"))
print("=" * 100)

direction_counts = torch.zeros(int(uenv.cfg.direction_num_classes), dtype=torch.long)
yaw_counts = torch.zeros(int(uenv.cfg.yaw_num_classes), dtype=torch.long)

sum_abs_cmd_vx = 0.0
sum_abs_cmd_vy = 0.0
sum_abs_cmd_wz = 0.0
sum_root_speed = 0.0
sum_goal_delta = 0.0
sum_reward = 0.0
sum_dir_switch = 0.0
sum_yaw_switch = 0.0
sum_cmd_delta = 0.0
sum_terminated = 0.0
sum_truncated = 0.0
n_samples = 0

prev_goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - uenv.robot.data.root_pos_w[:, :2], dim=-1)


def print_snapshot(step, reward=None, terminated=None, truncated=None):
    env_id = 0
    root = uenv.robot.data.root_pos_w
    vel = uenv.robot.data.root_lin_vel_w
    root_local = root[env_id, :2] - uenv.scene.env_origins[env_id, :2]
    goal_local = uenv.goal_pos_w[env_id, :2] - uenv.scene.env_origins[env_id, :2]
    goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - root[:, :2], dim=-1)

    if hasattr(uenv, "locomotion_command"):
        cmd = uenv.locomotion_command[env_id]
    else:
        cmd = uenv.locomotion_command_w[env_id]

    print("\n" + "-" * 100)
    print("step:", step)
    print("root_local_xy:", round_list(root_local))
    print("root_z:", round(scalar(root[env_id, 2]), 3))
    print("root_vel:", round_list(vel[env_id]))
    print("root_speed_xy:", round(scalar(torch.norm(vel[env_id, :2])), 3))
    print("goal_local_xy:", round_list(goal_local))
    print("goal_dist:", round(scalar(goal_dist[env_id]), 3))
    print("selected_direction_id:", int(uenv.selected_direction_ids[env_id].detach().cpu()))
    print("selected_yaw_id:", int(uenv.selected_yaw_ids[env_id].detach().cpu()))
    print("locomotion_cmd:", round_list(cmd))
    print("abs_cmd_wz:", round(abs(scalar(cmd[2])), 3))

    if hasattr(uenv, "raw_direction_switch_penalty"):
        print("dir_switch:", round(scalar(uenv.raw_direction_switch_penalty[env_id]), 3))
        print("yaw_switch:", round(scalar(uenv.raw_yaw_switch_penalty[env_id]), 3))
        print("cmd_delta:", round(scalar(uenv.command_delta_penalty[env_id]), 3))

    if hasattr(uenv, "obstacle_active"):
        obstacle_local = uenv.obstacle_pos_w[env_id, :2] - uenv.scene.env_origins[env_id, :2]
        print("obstacle_active:", bool(uenv.obstacle_active[env_id].detach().cpu()))
        print("obstacle_local_xy:", round_list(obstacle_local))
        print("obstacle_vel:", round_list(uenv.obstacle_vel_w[env_id]))

    if reward is not None:
        print("reward:", round(scalar(reward[env_id]), 3))
    if terminated is not None:
        print("terminated:", bool(terminated[env_id].detach().cpu()))
        print("truncated:", bool(truncated[env_id].detach().cpu()))

    for name in ["collision_buf", "out_of_road_buf", "reached_goal_buf", "fall_down_buf", "time_out_buf"]:
        if hasattr(uenv, name):
            print(f"{name}:", bool(getattr(uenv, name)[env_id].detach().cpu()))


print_snapshot(0)

with torch.inference_mode():
    for step in range(1, args.steps + 1):
        outputs = runner.agent.act(obs, timestep=step, timesteps=args.steps)
        actions = outputs[-1].get("mean_actions", outputs[0])
        obs, reward, terminated, truncated, info = env.step(actions)

        dir_ids = uenv.selected_direction_ids.detach().cpu()
        yaw_ids = uenv.selected_yaw_ids.detach().cpu()

        for d in dir_ids.tolist():
            if 0 <= int(d) < len(direction_counts):
                direction_counts[int(d)] += 1
        for y in yaw_ids.tolist():
            if 0 <= int(y) < len(yaw_counts):
                yaw_counts[int(y)] += 1

        if hasattr(uenv, "locomotion_command"):
            cmd_all = uenv.locomotion_command
        else:
            cmd_all = uenv.locomotion_command_w

        root_vel = uenv.robot.data.root_lin_vel_w
        goal_dist = torch.norm(uenv.goal_pos_w[:, :2] - uenv.robot.data.root_pos_w[:, :2], dim=-1)
        goal_delta = prev_goal_dist - goal_dist
        prev_goal_dist = goal_dist.clone()

        sum_abs_cmd_vx += scalar(cmd_all[:, 0].abs().mean())
        sum_abs_cmd_vy += scalar(cmd_all[:, 1].abs().mean())
        sum_abs_cmd_wz += scalar(cmd_all[:, 2].abs().mean())
        sum_root_speed += scalar(torch.norm(root_vel[:, :2], dim=-1).mean())
        sum_goal_delta += scalar(goal_delta.mean())
        sum_reward += scalar(reward.mean())
        sum_terminated += scalar(terminated.float().mean())
        sum_truncated += scalar(truncated.float().mean())

        if hasattr(uenv, "raw_direction_switch_penalty"):
            sum_dir_switch += scalar(uenv.raw_direction_switch_penalty.mean())
            sum_yaw_switch += scalar(uenv.raw_yaw_switch_penalty.mean())
            sum_cmd_delta += scalar(uenv.command_delta_penalty.mean())

        n_samples += 1

        if step in [1, 2, 3, 5, 10, 20] or step % args.print_every == 0:
            print_snapshot(step, reward=reward, terminated=terminated, truncated=truncated)

print("\n" + "=" * 100)
print("[SUMMARY]")
print("=" * 100)
total_dir = max(1, int(direction_counts.sum()))
total_yaw = max(1, int(yaw_counts.sum()))
print("direction_counts:", direction_counts.tolist())
print("yaw_counts:", yaw_counts.tolist())
print("direction_freq:", [round(float(x) / total_dir, 4) for x in direction_counts.tolist()])
print("yaw_freq:", [round(float(x) / total_yaw, 4) for x in yaw_counts.tolist()])
print("mean_abs_cmd_vx:", round(sum_abs_cmd_vx / max(1, n_samples), 4))
print("mean_abs_cmd_vy:", round(sum_abs_cmd_vy / max(1, n_samples), 4))
print("mean_abs_cmd_wz:", round(sum_abs_cmd_wz / max(1, n_samples), 4))
print("mean_root_speed_xy:", round(sum_root_speed / max(1, n_samples), 4))
print("mean_goal_delta_per_step:", round(sum_goal_delta / max(1, n_samples), 6))
print("mean_reward:", round(sum_reward / max(1, n_samples), 4))
print("mean_dir_switch:", round(sum_dir_switch / max(1, n_samples), 4))
print("mean_yaw_switch:", round(sum_yaw_switch / max(1, n_samples), 4))
print("mean_cmd_delta:", round(sum_cmd_delta / max(1, n_samples), 4))
print("mean_terminated:", round(sum_terminated / max(1, n_samples), 4))
print("mean_truncated:", round(sum_truncated / max(1, n_samples), 4))
print("=" * 100)

env.close()
simulation_app.close()
