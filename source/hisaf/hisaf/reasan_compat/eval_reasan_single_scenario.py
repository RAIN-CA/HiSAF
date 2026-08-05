"""单场景评估:REASAN完整系统(水平LiDAR+Filter+原始Locomotion+目标点驱动)
在HiSAF某一个具体场景下的表现,结果写成JSON文件。

架构严格照抄HiSAF自己验证过的scripts/skrl/eval.py + eval.sh模式:
每个场景一个完全独立的进程调用(不在同一个Kit实例里循环gym.make()/close()),
多场景循环放在外层bash脚本里,通过独立子进程实现,不在Python内部循环。
这是HiSAF自己的评估基础设施反复验证过的做法,不是我们自己发明的。
"""
import argparse
import json
import sys
import time
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", type=int, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_steps", type=int, default=1000)
parser.add_argument("--output_json", type=str, required=True)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import hisaf.tasks  # noqa: F401
import hisaf.reasan_compat.register_task  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

SCENARIO_NAMES = {
    1: "static_center", 2: "static_offset", 6: "static_danger_start",
    3: "dynamic_crossing", 4: "dynamic_left", 5: "dynamic_right", 8: "dynamic_algo_risk",
}


def print_progress(step: int, total: int, done_count: int, bar_len: int = 30):
    frac = (step + 1) / total
    filled = int(bar_len * frac)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(f"\r[EVAL] |{bar}| {step + 1}/{total} step  done_count={done_count}")
    sys.stdout.flush()


def main():
    scenario_name = SCENARIO_NAMES.get(args_cli.scenario, f"scenario_{args_cli.scenario}")
    print(f"[EVAL] scenario={args_cli.scenario}({scenario_name}) num_envs={args_cli.num_envs} steps={args_cli.num_steps}")

    env_cfg = parse_env_cfg("Isaac-HiSAF-Go2-Avoidance-REASAN-v0", device="cuda:0", num_envs=args_cli.num_envs)
    env_cfg.force_scenario = args_cli.scenario
    env_cfg.seed = args_cli.seed
    env = gym.make("Isaac-HiSAF-Go2-Avoidance-REASAN-v0", cfg=env_cfg)
    unwrapped = env.unwrapped

    obs, info = env.reset()
    action = torch.zeros(args_cli.num_envs, unwrapped.cfg.action_space, device="cuda:0")

    done_count = 0
    success_count = 0
    collision_count = 0
    fall_count = 0
    timeout_count = 0
    episode_len_sum = 0.0
    reward_sum = 0.0

    t_start = time.time()
    for i in range(args_cli.num_steps):
        obs, rew, terminated, truncated, info = env.step(action)
        reward_sum += float(rew.sum().item())
        done_mask = terminated | truncated
        n_done = int(done_mask.sum().item())
        if n_done > 0:
            collision = unwrapped._reasan_eval_last_collision
            fall_down = unwrapped._reasan_eval_last_fall_down
            reached_goal = unwrapped._reasan_eval_last_reached_goal
            ep_len = unwrapped._reasan_eval_episode_length_buf

            done_count += n_done
            collision_count += int((collision & done_mask).sum().item())
            fall_count += int((fall_down & done_mask).sum().item())
            timeout_count += int((truncated & done_mask).sum().item())
            success_count += int((reached_goal & ~collision & ~fall_down & done_mask).sum().item())
            episode_len_sum += float(ep_len[done_mask].float().sum().item())

        if (i + 1) % 5 == 0 or i == args_cli.num_steps - 1:
            print_progress(i, args_cli.num_steps, done_count)
    elapsed = time.time() - t_start
    print(f"\n[EVAL] 完成,耗时{elapsed:.1f}s")

    result = {
        "scenario": args_cli.scenario,
        "scenario_name": scenario_name,
        "num_envs": args_cli.num_envs,
        "steps": args_cli.num_steps,
        "done_count": done_count,
        "success_count": success_count,
        "collision_count": collision_count,
        "fall_count": fall_count,
        "timeout_count": timeout_count,
        "success_rate_per_done": success_count / max(done_count, 1),
        "collision_rate_per_done": collision_count / max(done_count, 1),
        "fall_rate_per_done": fall_count / max(done_count, 1),
        "timeout_rate_per_done": timeout_count / max(done_count, 1),
        "mean_episode_len": episode_len_sum / max(done_count, 1),
        "reward_mean": reward_sum / (args_cli.num_steps * args_cli.num_envs),
        "elapsed_s": elapsed,
        "seed": args_cli.seed,
    }

    with open(args_cli.output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[EVAL] 结果已写入: {args_cli.output_json}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
