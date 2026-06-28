#!/usr/bin/env bash
set -euo pipefail

HISAF_ROOT="/home/dion/workplace/HiSAF/hisaf"
ISAACLAB_ROOT="/isaac-sim/workplace/IsaacLab"

SCENARIO="${SCENARIO:-3}"
NUM_ENVS="${NUM_ENVS:-4}"
HEADLESS="${HEADLESS:-0}"
STEPS="${STEPS:-600}"
PRINT_EVERY="${PRINT_EVERY:-50}"
USE_POLICY="${USE_POLICY:-0}"

cd "${HISAF_ROOT}"

mkdir -p "${HISAF_ROOT}/tmp"

PY_SCRIPT="${HISAF_ROOT}/tmp/check_scene_visual_runtime.py"
LOG_FILE="${HISAF_ROOT}/tmp/check_scene_visual_s${SCENARIO}_headless${HEADLESS}_$(date +%Y%m%d_%H%M%S).log"

cat > "${PY_SCRIPT}" <<'PY'
from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", type=int, default=3)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--print_every", type=int, default=50)
parser.add_argument("--use_policy", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import hisaf.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASK_NAME = "Isaac-HiSAF-Go2-Avoidance-Direct-v0"

env_cfg = load_cfg_from_registry(TASK_NAME, "env_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.force_scenario = args.scenario
env_cfg.radar_bev_use_multimesh_raycaster = True
env_cfg.radar_bev_fallback_to_scaffold = False
env_cfg.debug_print = False

env = gym.make(TASK_NAME, cfg=env_cfg)
obs, _ = env.reset()
uenv = env.unwrapped

print("=" * 80)
print("[HiSAF] Scene visual/debug check")
print("=" * 80)
print("task:", TASK_NAME)
print("scenario:", args.scenario)
print("num_envs:", uenv.num_envs)
print("steps:", args.steps)
print("print_every:", args.print_every)
print("use_policy:", args.use_policy)
print("obs shape:", tuple(obs["policy"].shape))
print("observation_space:", uenv.cfg.observation_space)
print("action_space:", uenv.cfg.action_space)
print("history_len:", getattr(uenv, "radar_bev_history_len", None))
print("history_interval_steps:", getattr(uenv, "radar_bev_history_interval_steps", None))
print("history_buffer_size:", getattr(uenv, "radar_bev_history_buffer_size", None))
print("scenario_ids:", uenv.scenario_ids.detach().cpu().tolist())
print("=" * 80)

def summarize(tag: str, step: int, rew=None, terminated=None, truncated=None):
    root = uenv.robot.data.root_pos_w
    root_vel = uenv.robot.data.root_lin_vel_w
    obstacle = uenv.obstacle_pos_w
    obstacle_vel = uenv.obstacle_vel_w
    origins = uenv.scene.env_origins

    env_id = 0
    root_local = root[env_id, :2] - origins[env_id, :2]
    obs_local = obstacle[env_id, :2] - origins[env_id, :2]
    dist = torch.norm(obstacle[env_id, :2] - root[env_id, :2]).item()

    active = bool(uenv.obstacle_active[env_id].detach().cpu().item()) if hasattr(uenv, "obstacle_active") else True
    timer = float(uenv.obstacle_spawn_timer[env_id].detach().cpu()) if hasattr(uenv, "obstacle_spawn_timer") else 0.0
    radius = float(uenv.obstacle_radius_buf[env_id].detach().cpu()) if hasattr(uenv, "obstacle_radius_buf") else float(uenv.cfg.obstacle_radius)

    bev0 = float(obs_dict["policy"][env_id, 0:256].sum().detach().cpu())
    bev1 = float(obs_dict["policy"][env_id, 256:512].sum().detach().cpu()) if obs_dict["policy"].shape[1] >= 512 else -1.0
    goal = obs_dict["policy"][env_id, -2:].detach().cpu().tolist()

    print(f"\n[{tag}] step={step}")
    print("  root_local_xy:", [round(float(x), 3) for x in root_local.detach().cpu().tolist()])
    print("  root_z:", round(float(root[env_id, 2].detach().cpu()), 3))
    print("  root_vel:", [round(float(x), 3) for x in root_vel[env_id].detach().cpu().tolist()])
    print("  obstacle_active:", active)
    print("  obstacle_timer:", round(timer, 3))
    print("  obstacle_radius:", round(radius, 3))
    print("  obstacle_local_xy:", [round(float(x), 3) for x in obs_local.detach().cpu().tolist()])
    print("  obstacle_vel:", [round(float(x), 3) for x in obstacle_vel[env_id].detach().cpu().tolist()])
    print("  dist_robot_obstacle:", round(dist, 3))
    print("  bev_current_sum:", round(bev0, 3), "bev_prev1_sum:", round(bev1, 3))
    print("  goal_polar:", [round(float(x), 3) for x in goal])
    if hasattr(uenv, "locomotion_command"):
        print("  locomotion_cmd:", [round(float(x), 3) for x in uenv.locomotion_command[env_id].detach().cpu().tolist()])
    if hasattr(uenv, "selected_direction_id"):
        print("  selected_direction/yaw:", int(uenv.selected_direction_id[env_id]), int(uenv.selected_yaw_id[env_id]))
    if rew is not None:
        print("  reward:", round(float(rew[env_id].detach().cpu()), 3))
    if terminated is not None and truncated is not None:
        print("  terminated/truncated:", bool(terminated[env_id]), bool(truncated[env_id]))
        if hasattr(uenv, "collision_buf"):
            print(
                "  flags:",
                "collision=", bool(uenv.collision_buf[env_id]),
                "out_of_road=", bool(uenv.out_of_road_buf[env_id]),
                "reached_goal=", bool(uenv.reached_goal_buf[env_id]),
                "fall_down=", bool(uenv.fall_down_buf[env_id]),
                "time_out=", bool(uenv.time_out_buf[env_id]),
            )

obs_dict = obs
summarize("initial", 0)

# Default debug action: forward direction + neutral yaw.
actions = torch.zeros((uenv.num_envs, uenv.cfg.action_space), device=uenv.device)
actions[:, 0] = 3.0
neutral_yaw = int(uenv.cfg.yaw_num_classes) // 2
actions[:, int(uenv.cfg.direction_num_classes) + neutral_yaw] = 3.0

# Optional: use trained policy path via existing play script is preferred.
# This debug script focuses on scene logic, so USE_POLICY=0 is recommended.
for step in range(1, args.steps + 1):
    obs_dict, rew, terminated, truncated, info = env.step(actions)

    if step % args.print_every == 0 or step == 1:
        summarize("step", step, rew=rew, terminated=terminated, truncated=truncated)

env.close()
simulation_app.close()
PY

echo "============================================================"
echo "[HiSAF] Scene visual/debug check"
echo "TIME=$(date --iso-8601=seconds)"
echo "HISAF_ROOT=${HISAF_ROOT}"
echo "SCENARIO=${SCENARIO}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "HEADLESS=${HEADLESS}"
echo "STEPS=${STEPS}"
echo "PRINT_EVERY=${PRINT_EVERY}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

if [ "${HEADLESS}" = "1" ]; then
  "${ISAACLAB_ROOT}/isaaclab.sh" -p "${PY_SCRIPT}" \
    --headless \
    --scenario "${SCENARIO}" \
    --num_envs "${NUM_ENVS}" \
    --steps "${STEPS}" \
    --print_every "${PRINT_EVERY}" \
    --use_policy "${USE_POLICY}" \
    2>&1 | tee "${LOG_FILE}"
else
  "${ISAACLAB_ROOT}/isaaclab.sh" -p "${PY_SCRIPT}" \
    --scenario "${SCENARIO}" \
    --num_envs "${NUM_ENVS}" \
    --steps "${STEPS}" \
    --print_every "${PRINT_EVERY}" \
    --use_policy "${USE_POLICY}" \
    2>&1 | tee "${LOG_FILE}"
fi
