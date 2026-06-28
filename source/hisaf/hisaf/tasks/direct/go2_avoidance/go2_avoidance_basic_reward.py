from __future__ import annotations

import torch


def compute_basic_abs_reward(env) -> torch.Tensor:
    """Basic ABS-style reward for current HiSAF stage.

    This intentionally disables the previous state-splitting / dynamic-hazard /
    recenter / directional-avoidance shaping terms.

    Kept terms:
        - dense progress toward goal
        - dense goal-distance reduction
        - small time penalty
        - obstacle proximity / collision penalty
        - off-road penalty
        - fall penalty
        - terminal goal bonus
        - mild goal-distance cost

    This is meant as a cleaner reward baseline for the 5-step predictive
    transformer stage.
    """

    cfg = env.cfg
    root_pos = env.robot.data.root_pos_w

    env._compute_goal_command()

    to_goal_w = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

    prev_root_pos = env.last_robot_pos_w.clone()
    movement = root_pos[:, :2] - prev_root_pos[:, :2]
    progress = torch.sum(movement * env.command_dir_w, dim=-1)
    goal_dist_delta = env.prev_goal_dist - goal_dist
    prev_local_y = prev_root_pos[:, 1] - env.scene.env_origins[:, 1]

    env.last_robot_pos_w[:] = root_pos
    env.prev_goal_dist[:] = goal_dist
    env.progress_buf += progress

    dist_to_obstacle = torch.norm((env.obstacle_pos_w - root_pos)[:, :2], dim=-1)
    is_baseline = env.scenario_ids == 0
    obstacle_considered = (~is_baseline) & env.obstacle_active

    logical_radius = env.obstacle_radius_buf
    collision_distance = logical_radius + float(cfg.robot_safe_radius) * 0.5
    collision = obstacle_considered & (dist_to_obstacle < collision_distance)

    safe_dist = logical_radius + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
    proximity_penalty = torch.clamp(safe_dist - dist_to_obstacle, min=0.0) / safe_dist.clamp_min(1.0e-6)
    proximity_penalty = proximity_penalty * obstacle_considered.float()

    local_y = root_pos[:, 1] - env.scene.env_origins[:, 1]
    out_of_road = torch.abs(local_y) > float(cfg.road_width) * 0.5

    fall_down = root_pos[:, 2] < float(cfg.fall_height_threshold)
    reached_goal = goal_dist < float(cfg.reached_goal_radius)

    # ------------------------------------------------------------
    # Dynamic crossing extension.
    #
    # Use each env's current obstacle position and velocity. The policy is not
    # forced to always follow the obstacle's passed side: when the robot is
    # clearly faster and can arrive before the obstacle, front-side passing is
    # allowed; otherwise rear/passed-side passing is preferred. Ambiguous timing
    # mainly increases danger-zone pressure instead of imposing a hard side.
    # ------------------------------------------------------------
    is_dynamic = (env.scenario_ids == 3) | (env.scenario_ids == 4) | (env.scenario_ids == 5)

    rel_obstacle_xy = env.obstacle_pos_w[:, :2] - root_pos[:, :2]
    goal_dir = env.command_dir_w
    lateral_dir = torch.stack((-goal_dir[:, 1], goal_dir[:, 0]), dim=-1)

    obstacle_along_goal = torch.sum(rel_obstacle_xy * goal_dir, dim=-1)
    obstacle_lateral_signed = torch.sum(rel_obstacle_xy * lateral_dir, dim=-1)
    obstacle_lateral_to_path = torch.abs(obstacle_lateral_signed)
    obstacle_local_y = env.obstacle_pos_w[:, 1] - env.scene.env_origins[:, 1]

    obstacle_vel_xy = env.obstacle_vel_w[:, :2]
    obstacle_lateral_speed = torch.sum(obstacle_vel_xy * lateral_dir, dim=-1)
    obstacle_lateral_speed_abs = torch.abs(obstacle_lateral_speed)

    moving_dynamic = is_dynamic & env.obstacle_active & (
        obstacle_lateral_speed_abs > float(cfg.dynamic_time_min_obstacle_speed)
    )

    corridor_state = (
        moving_dynamic
        & (obstacle_along_goal > float(cfg.dynamic_time_min_along))
        & (obstacle_along_goal < goal_dist)
        & (obstacle_lateral_to_path < float(cfg.dynamic_time_corridor_width))
        & (torch.abs(obstacle_local_y) <= float(cfg.road_width) * 0.5 + float(cfg.dynamic_time_road_margin))
        & (~reached_goal)
    )

    robot_vel_xy = env.robot.data.root_lin_vel_w[:, :2]
    robot_speed_along_goal = torch.sum(robot_vel_xy * goal_dir, dim=-1).clamp_min(
        float(cfg.dynamic_time_min_robot_speed)
    )
    t_robot_to_cross = obstacle_along_goal.clamp_min(0.0) / robot_speed_along_goal
    t_obstacle_to_path = obstacle_lateral_to_path / obstacle_lateral_speed_abs.clamp_min(
        float(cfg.dynamic_time_min_obstacle_speed)
    )

    obstacle_closing_path = obstacle_lateral_signed * obstacle_lateral_speed < 0.0
    obstacle_moving_away = obstacle_lateral_signed * obstacle_lateral_speed > 0.0
    time_margin = t_obstacle_to_path - t_robot_to_cross

    front_state = corridor_state & obstacle_closing_path & (time_margin > float(cfg.dynamic_time_front_margin_s))
    rear_state = corridor_state & (
        obstacle_moving_away | (time_margin < -float(cfg.dynamic_time_rear_margin_s))
    )
    uncertain_state = corridor_state & (~front_state) & (~rear_state)

    # Future side is where the obstacle is moving into. Rear/passed side is opposite.
    front_side_sign = torch.sign(obstacle_lateral_speed)
    rear_side_sign = -torch.sign(obstacle_lateral_speed)
    target_side_sign = torch.where(
        front_state,
        front_side_sign,
        torch.where(rear_state, rear_side_sign, torch.zeros_like(front_side_sign)),
    )
    has_target_side = target_side_sign != 0.0

    step_scale = max(float(cfg.dynamic_time_step_scale), 1.0e-6)
    movement_lateral = torch.sum(movement * lateral_dir, dim=-1)
    target_side_progress = torch.clamp(movement_lateral * target_side_sign / step_scale, min=0.0, max=1.0)
    wrong_side_progress = torch.clamp(-movement_lateral * target_side_sign / step_scale, min=0.0, max=1.0)

    target_y = target_side_sign * float(cfg.dynamic_time_target_y_abs)
    prev_dist_to_target_lane = torch.abs(prev_local_y - target_y)
    curr_dist_to_target_lane = torch.abs(local_y - target_y)
    target_lane_approach = torch.clamp(
        (prev_dist_to_target_lane - curr_dist_to_target_lane) / step_scale,
        min=0.0,
        max=1.0,
    )

    positive_y_selected = (
        (env.selected_direction_ids == 2)
        | (env.selected_direction_ids == 4)
        | (env.selected_direction_ids == 5)
    )
    negative_y_selected = (
        (env.selected_direction_ids == 3)
        | (env.selected_direction_ids == 6)
        | (env.selected_direction_ids == 7)
    )
    target_side_action = torch.where(target_side_sign > 0.0, positive_y_selected, negative_y_selected)
    wrong_side_action = torch.where(target_side_sign > 0.0, negative_y_selected, positive_y_selected)

    dynamic_time_side_reward = has_target_side.float() * (
        float(cfg.reward_dynamic_time_side_weight) * target_side_progress
        + float(cfg.reward_dynamic_time_side_approach_weight) * target_lane_approach
        + float(cfg.reward_dynamic_time_side_action_weight) * target_side_action.float()
    )
    dynamic_wrong_side_penalty = has_target_side.float() * (
        float(cfg.reward_dynamic_wrong_side_penalty_weight) * wrong_side_progress
        + float(cfg.reward_dynamic_wrong_side_action_penalty) * wrong_side_action.float()
    )

    danger_dist = logical_radius + float(cfg.robot_safe_radius) + float(cfg.dynamic_danger_margin)
    danger_ratio = torch.clamp(
        (danger_dist - dist_to_obstacle) / danger_dist.clamp_min(1.0e-6),
        min=0.0,
        max=1.0,
    )
    danger_power = max(float(cfg.dynamic_danger_penalty_power), 1.0)
    dynamic_danger_gate = corridor_state if bool(cfg.dynamic_danger_path_only) else moving_dynamic
    dynamic_danger_zone_penalty = dynamic_danger_gate.float() * torch.pow(danger_ratio, danger_power)
    dynamic_uncertain_danger_zone_penalty = uncertain_state.float() * torch.pow(danger_ratio, danger_power)

    reward = (
        float(cfg.reward_progress_weight) * progress
        + float(cfg.reward_goal_distance_delta_weight) * goal_dist_delta
        - float(cfg.reward_goal_distance_weight) * (goal_dist / max(float(cfg.goal_x), 1.0))
        - float(cfg.reward_time_penalty)
        - float(cfg.reward_proximity_weight) * proximity_penalty
        - float(cfg.reward_collision_weight) * collision.float()
        - float(cfg.reward_out_of_road_weight) * out_of_road.float()
        - float(cfg.reward_fall_weight) * fall_down.float()
        + float(cfg.reward_reached_goal_weight) * reached_goal.float()
        + dynamic_time_side_reward
        - dynamic_wrong_side_penalty
        - float(cfg.reward_dynamic_danger_zone_weight) * dynamic_danger_zone_penalty
        - float(cfg.reward_dynamic_uncertain_danger_zone_weight) * dynamic_uncertain_danger_zone_penalty
    )

    return reward
