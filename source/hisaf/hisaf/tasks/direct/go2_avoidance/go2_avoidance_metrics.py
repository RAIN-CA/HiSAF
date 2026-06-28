from __future__ import annotations

import csv
import os
from pathlib import Path

import torch


_METRIC_FIELDS = [
    "step",
    "episode_step_mean",
    "scenario_mean",
    "reward_mean",
    "reward_min",
    "reward_max",
    "goal_dist_mean",
    "obstacle_dist_mean",
    "obstacle_dist_min",
    "dynamic_active_rate",
    "dynamic_corridor_rate",
    "front_state_rate",
    "rear_state_rate",
    "uncertain_state_rate",
    "danger_zone_rate",
    "target_side_progress_mean",
    "wrong_side_progress_mean",
    "target_side_action_rate",
    "wrong_side_action_rate",
    "cmd_vx_mean",
    "cmd_vy_mean",
    "cmd_wz_mean",
    "cmd_wz_abs_mean",
    "heading_error_abs_mean",
    "command_update_rate",
    "selected_forward_rate",
    "selected_left_rate",
    "selected_right_rate",
    "selected_stop_rate",
]


def _scalar(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().mean().cpu().item())
    return float(x)


def init_hisaf_metrics(env) -> None:
    env.hisaf_metrics_step = 0
    env.hisaf_metrics_csv_path = None

    if os.environ.get("HISAF_METRICS_ENABLE", "0") != "1":
        return
    if os.environ.get("HISAF_METRICS_CSV", "1") != "1":
        return

    log_dir = getattr(env.cfg, "log_dir", None)
    if not log_dir:
        log_dir = os.environ.get("HISAF_METRICS_DIR", "tmp/hisaf_metrics")

    metrics_dir = Path(log_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    env.hisaf_metrics_csv_path = metrics_dir / "hisaf_train_metrics.csv"


@torch.no_grad()
def update_hisaf_metrics(env, reward: torch.Tensor) -> None:
    if os.environ.get("HISAF_METRICS_ENABLE", "0") != "1":
        return

    env.hisaf_metrics_step = int(getattr(env, "hisaf_metrics_step", 0)) + 1

    root_pos = env.robot.data.root_pos_w
    to_goal = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal, dim=-1).clamp_min(1.0e-6)
    goal_dir = getattr(env, "command_dir_w", to_goal / goal_dist.unsqueeze(-1))
    lateral_dir = torch.stack((-goal_dir[:, 1], goal_dir[:, 0]), dim=-1)

    rel_obstacle_xy = env.obstacle_pos_w[:, :2] - root_pos[:, :2]
    obstacle_along_goal = torch.sum(rel_obstacle_xy * goal_dir, dim=-1)
    obstacle_lateral_signed = torch.sum(rel_obstacle_xy * lateral_dir, dim=-1)
    obstacle_lateral_to_path = torch.abs(obstacle_lateral_signed)

    obstacle_vel_xy = env.obstacle_vel_w[:, :2]
    obstacle_lateral_speed = torch.sum(obstacle_vel_xy * lateral_dir, dim=-1)
    obstacle_lateral_speed_abs = torch.abs(obstacle_lateral_speed)

    dist_to_obstacle = torch.norm(rel_obstacle_xy, dim=-1)
    is_dynamic = (env.scenario_ids == 3) | (env.scenario_ids == 4) | (env.scenario_ids == 5)
    moving_dynamic = is_dynamic & env.obstacle_active & (
        obstacle_lateral_speed_abs > float(getattr(env.cfg, "dynamic_time_min_obstacle_speed", 0.05))
    )

    obstacle_local_y = env.obstacle_pos_w[:, 1] - env.scene.env_origins[:, 1]
    corridor = (
        moving_dynamic
        & (obstacle_along_goal > float(getattr(env.cfg, "dynamic_time_min_along", 0.20)))
        & (obstacle_along_goal < goal_dist)
        & (obstacle_lateral_to_path < float(getattr(env.cfg, "dynamic_time_corridor_width", 1.05)))
        & (
            torch.abs(obstacle_local_y)
            <= float(env.cfg.road_width) * 0.5 + float(getattr(env.cfg, "dynamic_time_road_margin", 0.25))
        )
    )

    robot_speed_along_goal = torch.sum(env.robot.data.root_lin_vel_w[:, :2] * goal_dir, dim=-1).clamp_min(
        float(getattr(env.cfg, "dynamic_time_min_robot_speed", 0.25))
    )
    t_robot = obstacle_along_goal.clamp_min(0.0) / robot_speed_along_goal
    t_obstacle = obstacle_lateral_to_path / obstacle_lateral_speed_abs.clamp_min(
        float(getattr(env.cfg, "dynamic_time_min_obstacle_speed", 0.05))
    )
    time_margin = t_obstacle - t_robot

    closing = obstacle_lateral_signed * obstacle_lateral_speed < 0.0
    moving_away = obstacle_lateral_signed * obstacle_lateral_speed > 0.0

    front_state = corridor & closing & (time_margin > float(getattr(env.cfg, "dynamic_time_front_margin_s", 0.45)))
    rear_state = corridor & (moving_away | (time_margin < -float(getattr(env.cfg, "dynamic_time_rear_margin_s", 0.25))))
    uncertain_state = corridor & (~front_state) & (~rear_state)

    front_side_sign = torch.sign(obstacle_lateral_speed)
    rear_side_sign = -torch.sign(obstacle_lateral_speed)
    target_side_sign = torch.where(
        front_state,
        front_side_sign,
        torch.where(rear_state, rear_side_sign, torch.zeros_like(front_side_sign)),
    )

    cmd_y = env.locomotion_command_w[:, 1]
    target_side_progress = torch.clamp(cmd_y * target_side_sign, min=0.0)
    wrong_side_progress = torch.clamp(-cmd_y * target_side_sign, min=0.0)

    selected_direction_ids = getattr(env, "selected_direction_ids", torch.zeros(env.num_envs, device=env.device, dtype=torch.long))
    positive_y_selected = (selected_direction_ids == 2) | (selected_direction_ids == 4) | (selected_direction_ids == 5)
    negative_y_selected = (selected_direction_ids == 3) | (selected_direction_ids == 6) | (selected_direction_ids == 7)

    target_side_action = torch.where(target_side_sign > 0.0, positive_y_selected, negative_y_selected)
    wrong_side_action = torch.where(target_side_sign > 0.0, negative_y_selected, positive_y_selected)

    logical_radius = env.obstacle_radius_buf
    danger_dist = logical_radius + float(env.cfg.robot_safe_radius) + float(getattr(env.cfg, "dynamic_danger_margin", 0.55))
    danger_zone = moving_dynamic & (dist_to_obstacle < danger_dist)

    forward_selected = (selected_direction_ids == 0) | (selected_direction_ids == 4) | (selected_direction_ids == 6)
    left_selected = positive_y_selected
    right_selected = negative_y_selected
    stop_selected = selected_direction_ids == 8

    to_goal_b = env._world_xy_to_base_xy(to_goal)
    heading_error_abs = torch.abs(torch.atan2(to_goal_b[:, 1], to_goal_b[:, 0]))
    update_mask = getattr(env, "locomotion_command_update_mask", torch.zeros(env.num_envs, device=env.device, dtype=torch.bool))

    row = {
        "step": int(env.hisaf_metrics_step),
        "episode_step_mean": _scalar(env.episode_length_buf.float()),
        "scenario_mean": _scalar(env.scenario_ids.float()),
        "reward_mean": _scalar(reward.mean()),
        "reward_min": _scalar(reward.min()),
        "reward_max": _scalar(reward.max()),
        "goal_dist_mean": _scalar(goal_dist.mean()),
        "obstacle_dist_mean": _scalar(dist_to_obstacle.mean()),
        "obstacle_dist_min": _scalar(dist_to_obstacle.min()),
        "dynamic_active_rate": _scalar(moving_dynamic.float().mean()),
        "dynamic_corridor_rate": _scalar(corridor.float().mean()),
        "front_state_rate": _scalar(front_state.float().mean()),
        "rear_state_rate": _scalar(rear_state.float().mean()),
        "uncertain_state_rate": _scalar(uncertain_state.float().mean()),
        "danger_zone_rate": _scalar(danger_zone.float().mean()),
        "target_side_progress_mean": _scalar((target_side_progress * corridor.float()).mean()),
        "wrong_side_progress_mean": _scalar((wrong_side_progress * corridor.float()).mean()),
        "target_side_action_rate": _scalar((target_side_action.float() * corridor.float()).mean()),
        "wrong_side_action_rate": _scalar((wrong_side_action.float() * corridor.float()).mean()),
        "cmd_vx_mean": _scalar(env.locomotion_command_w[:, 0].mean()),
        "cmd_vy_mean": _scalar(env.locomotion_command_w[:, 1].mean()),
        "cmd_wz_mean": _scalar(env.locomotion_command_w[:, 2].mean()),
        "cmd_wz_abs_mean": _scalar(torch.abs(env.locomotion_command_w[:, 2]).mean()),
        "heading_error_abs_mean": _scalar(heading_error_abs.mean()),
        "command_update_rate": _scalar(update_mask.float().mean()),
        "selected_forward_rate": _scalar(forward_selected.float().mean()),
        "selected_left_rate": _scalar(left_selected.float().mean()),
        "selected_right_rate": _scalar(right_selected.float().mean()),
        "selected_stop_rate": _scalar(stop_selected.float().mean()),
    }

    log = env.extras.setdefault("log", {}) if hasattr(env, "extras") else {}
    for k, v in row.items():
        if k != "step":
            log[f"hisaf/{k}"] = v

    interval = max(int(os.environ.get("HISAF_METRICS_INTERVAL_STEPS", "200")), 1)
    csv_path = getattr(env, "hisaf_metrics_csv_path", None)

    if csv_path is not None and env.hisaf_metrics_step % interval == 0:
        write_header = not Path(csv_path).exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_METRIC_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
