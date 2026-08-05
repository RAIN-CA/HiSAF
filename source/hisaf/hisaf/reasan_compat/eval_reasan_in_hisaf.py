"""批量评估:REASAN完整系统(水平LiDAR+Filter+原始Locomotion+目标点驱动)
在HiSAF场景下的静态/动态避障表现。

统计口径: 读取Go2AvoidanceEnvREASAN._get_dones()覆盖方法里快照下来的
self._reasan_eval_xxx系列属性,不直接读HiSAF原生的self._last_xxx/
self.episode_length_buf —— 已实测确认后者会在本次env.step()返回之前
被IsaacLab基类的reset逻辑清零/覆盖,直接读取会得到不可信的数字
(实测episode_length_buf在timeout触发的同一step被清零为0)。
"""
import argparse
import sys
import time
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_steps", type=int, default=1500)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import hisaf.tasks  # noqa: F401
import hisaf.reasan_compat.register_task  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

SCENARIOS = {
    1: "static_center",
    2: "static_offset",
    6: "static_danger_start",
    3: "dynamic_crossing",
    4: "dynamic_left",
    5: "dynamic_right",
    8: "dynamic_algo_risk",
}


def print_progress(scenario_name: str, step: int, total: int, done_count: int, bar_len: int = 30):
    frac = (step + 1) / total
    filled = int(bar_len * frac)
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stdout.write(
        f"\r[EVAL] {scenario_name:>22} |{bar}| {step + 1}/{total} step  done_count={done_count}"
    )
    sys.stdout.flush()


results = {}

for scenario_id, scenario_name in SCENARIOS.items():
    env_cfg = parse_env_cfg("Isaac-HiSAF-Go2-Avoidance-REASAN-v0", device="cuda:0", num_envs=args_cli.num_envs)
    env_cfg.force_scenario = scenario_id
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

    t_start = time.time()
    for i in range(args_cli.num_steps):
        obs, rew, terminated, truncated, info = env.step(action)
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
            print_progress(scenario_name, i, args_cli.num_steps, done_count)
    elapsed = time.time() - t_start
    print(f"  [耗时 {elapsed:.1f}s]")

    results[scenario_name] = {
        "done_count": done_count,
        "success_rate": success_count / max(done_count, 1),
        "collision_rate": collision_count / max(done_count, 1),
        "fall_rate": fall_count / max(done_count, 1),
        "timeout_rate": timeout_count / max(done_count, 1),
        "mean_episode_len": episode_len_sum / max(done_count, 1),
    }

    print(f"[EVAL] scenario={scenario_name}(id={scenario_id}) done_count={done_count} "
          f"success={results[scenario_name]['success_rate']*100:.1f}% "
          f"collision={results[scenario_name]['collision_rate']*100:.1f}% "
          f"fall={results[scenario_name]['fall_rate']*100:.1f}% "
          f"timeout={results[scenario_name]['timeout_rate']*100:.1f}% "
          f"mean_ep_len={results[scenario_name]['mean_episode_len']:.1f}")

    env.close()

print("=" * 70)
print("[EVAL] 汇总")
print(f"{'scenario':>22} {'done':>6} {'success%':>9} {'collision%':>11} {'fall%':>7} {'timeout%':>9} {'ep_len':>7}")
for name, r in results.items():
    print(f"{name:>22} {r['done_count']:>6} {r['success_rate']*100:>9.1f} "
          f"{r['collision_rate']*100:>11.1f} {r['fall_rate']*100:>7.1f} "
          f"{r['timeout_rate']*100:>9.1f} {r['mean_episode_len']:>7.1f}")
print("=" * 70)

simulation_app.close()
