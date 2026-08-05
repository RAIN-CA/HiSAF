from __future__ import annotations

import os
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from hisaf.sensor.reasan_lidar_pattern import ReasanRay3x180PatternCfg
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from hisaf.locomotion import (
    Go2OfficialJointPositionActionBridge,
    IsaacLabOfficialGo2FlatLocomotion,
    JointPDStandLocomotion,
    RslRlGo2FlatLocomotion,
)
from hisaf.paths import LOCOMOTION_POLICY_PATH
from .go2_avoidance_basic_reward import (
    compute_basic_abs_reward,
    compute_multidynamic_stage_b_basic_reward,
    compute_multidynamic_stage_b_flexible_single_anchor_reward,
)
from .go2_avoidance_metrics import init_hisaf_metrics, update_hisaf_metrics


SCENARIO_BASELINE = 0
SCENARIO_STATIC_CENTER = 1
SCENARIO_STATIC_OFFSET = 2
SCENARIO_DYNAMIC_CROSSING = 3
SCENARIO_DYNAMIC_LEFT = 4
SCENARIO_DYNAMIC_RIGHT = 5
SCENARIO_STATIC_DANGER_START = 6
SCENARIO_CLEAR_STRAIGHT_STRICT = 7
SCENARIO_DYNAMIC_ALGO_RISK = 8
SCENARIO_MULTI_DYNAMIC_CROSSING_2 = 9
SCENARIO_MULTI_DYNAMIC_CROSSING_3 = 10
SCENARIO_DYNAMIC_TRANSFER_FAST = 11
SCENARIO_DYNAMIC_TRANSFER_EARLY = 12
SCENARIO_DYNAMIC_TRANSFER_LATE = 13
SCENARIO_DYNAMIC_TRANSFER_DIAGONAL = 14


@configclass
class Go2AvoidanceEnvCfg(DirectRLEnvCfg):
    """HiSAF Go2 avoidance task.

    High-frequency model:
        input  = BEV occupancy + robot-base waypoint
        output = 3 vx logits + 3 vy logits + 3 wz logits

    Low-level locomotion:
        IsaacLab-native Go2 flat velocity JIT policy.
    """

    # Match official Isaac-Velocity-Flat-Unitree-Go2-v0 timing:
    # physics dt = 0.005, decimation = 4, env step = 0.02
    episode_length_s = 18.0
    decimation = 4

    # 3 vx classes + 3 vy classes + 3 wz/yaw-rate classes
    action_space = 9

    # Temporal BEV history 12x16x16 + goal polar [distance_norm, heading_error_norm]
    observation_space = 3074
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4,
        env_spacing=4.0,
        replicate_physics=True,
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    robot = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Multi-mesh ray caster used as radar-like BEV height scanner.
    #
    # It is attached to the robot base and casts a 16x16 grid of downward rays.
    # Occupancy rule in _build_radar_bev_observation():
    #     average height in cell > radar_bev_height_threshold -> occupied
    #
    # Notes:
    # - Obstacle is per-env and can move, so track_mesh_transforms=True.
    # - Ground is shared across envs.
    # - debug_vis=False for headless / training stability.
    height_scanner = MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base",
        update_period=0.02,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 1.0)),
        ray_alignment="yaw",
        pattern_cfg=GridPatternCfg(
            # 4m x 4m centered BEV with 16 x 16 rays.
            # GridPatternCfg uses endpoint-inclusive spacing, so 4 / (16 - 1).
            resolution=0.2666666667,
            size=(4.0, 4.0),
            direction=(0.0, 0.0, -1.0),
            ordering="xy",
        ),
        max_distance=3.0,
        debug_vis=False,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/Obstacle",
                is_shared=False,
                merge_prim_meshes=True,
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/ground",
                is_shared=True,
                merge_prim_meshes=True,
                track_mesh_transforms=False,
            ),
        ],
    )

    # REASAN迁移评估专用的水平LiDAR,不影响HiSAF自己的height_scanner。
    # 原样复刻REASAN raycaster_measure在num_ray_centers=1配置下的布局:
    # 3圈180条水平射线,叠在z=0.0/0.1/0.2m三个高度上。
    # 挂载点/ray_alignment对齐REASAN go2_filter_env_cfg.py里
    # raycaster_measure的写法(yaw对齐,不跟随横滚俯仰)。
    reasan_lidar = MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base",
        update_period=0.02,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=ReasanRay3x180PatternCfg(),
        max_distance=6.0,
        debug_vis=False,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/Obstacle",
                is_shared=False,
                merge_prim_meshes=True,
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/ground",
                is_shared=True,
                merge_prim_meshes=True,
                track_mesh_transforms=False,
            ),
        ],
    )

    obstacle = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle",
        spawn=sim_utils.CylinderCfg(
            radius=0.35,
            height=0.7,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.15, 0.05),
                roughness=0.7,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(100.0, 100.0, 0.35),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    obstacle_1 = obstacle.replace(
        prim_path="/World/envs/env_.*/Obstacle1",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(102.0, 100.0, 0.35),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )
    obstacle_2 = obstacle.replace(
        prim_path="/World/envs/env_.*/Obstacle2",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(104.0, 100.0, 0.35),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # Route and scenario parameters
    road_length = 8.0
    road_width = 4.0
    goal_x = 8.0
    # Goal is considered reached inside this radius around goal_pos_w.
    reached_goal_radius = 0.7

    obstacle_radius = 0.35
    safety_margin = 0.25
    collision_distance = 0.45

    # Scenario randomization / logical obstacle radius.
    # The physical cylinder remains CylinderCfg(radius=0.35) for robustness.
    # The logical radius is used for safe spawning and reward/termination thresholds.
    obstacle_radius_min = 0.30
    obstacle_radius_max = 0.45
    robot_safe_radius = 0.45
    obstacle_spawn_clearance_base = 0.20
    obstacle_spawn_clearance_rand = 0.25
    # Avoid spawning obstacles too close to the terminal goal area.
    obstacle_goal_clearance_radius = 1.4
    obstacle_spawn_max_attempts = 16

    # Static obstacle randomization.
    static_obstacle_x_min = 3.2
    static_obstacle_x_max_margin = 2.0
    static_center_y_abs = 0.35
    static_offset_y_min = 0.35
    static_offset_y_max_ratio = 0.45
    static_obstacle_mirror_pairs = True

    # Fixed mid-route obstacle x.
    # Keep y randomized/mirrored so the policy learns left/right avoidance,
    # but remove front/back x randomness that encourages premature side detours.
    obstacle_mid_x = 4.6
    obstacle_x_jitter = 0.0

    # Dynamic one-way crossing randomization.
    # The obstacle now appears at episode start for dynamic scenarios.
    # Narrower spawn/exit margins force earlier interaction with the road corridor
    # instead of allowing the policy to simply sprint before the obstacle arrives.
    dynamic_obstacle_x_min = 3.2
    dynamic_obstacle_x_max_margin = 2.0
    dynamic_obstacle_spawn_y_margin = 1.00
    dynamic_obstacle_exit_y_margin = 1.10
    dynamic_obstacle_spawn_delay_min_s = 0.0
    dynamic_obstacle_spawn_delay_max_s = 0.0
    dynamic_obstacle_min_speed = 0.30
    dynamic_obstacle_max_speed = 1.20
    dynamic_obstacle_mirror_pairs = True
    # Current stage: each dynamic obstacle crosses once per episode only.
    dynamic_obstacle_single_pass = True

    # DynamicTransfer evaluation scenarios.
    # Observation/action space is unchanged for zero-shot evaluation.
    dynamic_transfer_fast_min_speed = 1.35
    dynamic_transfer_fast_max_speed = 1.80
    dynamic_transfer_early_x = 2.8
    dynamic_transfer_late_x = 5.8
    dynamic_transfer_diagonal_x_speed_ratio = 0.35

    # Stage-training default:
    #   Baseline scenario 0 is intentionally excluded from mixed training because
    #   scenario 7 provides the no-obstacle straight-driving behavior with stricter
    #   road-off constraints and clearer reward.
    #   Override without editing code:
    #       HISAF_ENABLED_SCENARIOS=1,2,3,4,5,6,7,8
    #       STAGE_A_SCENARIOS=1,2,3,4,5,6,7,8
    enabled_scenarios = (
        SCENARIO_STATIC_CENTER,
        SCENARIO_STATIC_OFFSET,
        SCENARIO_DYNAMIC_CROSSING,
        SCENARIO_DYNAMIC_LEFT,
        SCENARIO_DYNAMIC_RIGHT,
        SCENARIO_STATIC_DANGER_START,
        SCENARIO_CLEAR_STRAIGHT_STRICT,
        SCENARIO_DYNAMIC_ALGO_RISK,
    )
    force_scenario = -1

    # Low-level locomotion
    locomotion_mode = "rsl_rl_checkpoint"
    locomotion_policy_path = str(LOCOMOTION_POLICY_PATH)
    locomotion_action_scale = 0.25

    # Reset randomization. Keep off by default for deterministic debugging.
    locomotion_reset_randomize = False
    # Independent yaw-only reset randomization. This improves robustness without
    # randomizing start xy or root velocities.
    reset_randomize_yaw = True
    reset_base_xy_range = 0.05
    reset_base_yaw_range = 0.20
    reset_base_lin_vel_range = 0.05
    reset_base_ang_vel_range = 0.05
    reset_joint_pos_noise = 0.01

    # Command classes
    base_command_vx = 2.000
    max_command_vx = 2.000
    # Lateral range follows the 3ms locomotion prior range by default.
    max_command_vy = 1.000
    # Keep yaw control available, but avoid full-speed spinning/persistent head swinging.
    max_command_wz = 0.500
    # Model action logits are component-wise velocity classes.
    # Keep the 9D action space for checkpoint/model compatibility.
    # In goal_heading mode the model's wz logits are decoded for diagnostics only;
    # the executed yaw rate is generated by a proportional controller toward goal_pos_w.
    vx_num_classes = 3
    vy_num_classes = 3
    yaw_num_classes = 3

    # Yaw control mode for training/play.
    #   "policy":       execute model-selected yaw-rate class.
    #   "goal_heading": ignore model yaw logits and force yaw toward the goal.
    yaw_control_mode = "goal_heading"
    goal_heading_wz_kp = 1.2
    goal_heading_wz_max = 0.5
    goal_heading_wz_deadband = 0.04
    goal_heading_disable_radius = 0.7
    goal_heading_slow_radius = 1.2

    # Derived 9-way direction id is retained for old reward diagnostics.
    direction_num_classes = 9
    command_smoothing_alpha = 0.55

    # Bridge layer between high-level avoidance policy and low-level locomotion prior.
    #
    # Official IsaacLab velocity locomotion runs low-level policy at 50Hz
    # but holds sampled velocity commands for long intervals
    # (base_velocity.resampling_time_range=(10.0, 10.0)).
    #
    # For avoidance we still need faster command changes than 10s, but should not
    # republish a new command every 20ms when the discrete high-level class is unchanged.
    locomotion_command_hold_if_class_unchanged = True
    locomotion_command_publish_interval_s = 0.10
    locomotion_command_update_on_class_change = True
    locomotion_command_rate_limit = True
    locomotion_command_max_lin_accel = 6.0
    locomotion_command_max_ang_accel = 8.0
    locomotion_command_deadband = 1.0e-4
    reward_no_progress_threshold = 0.002
    reward_no_progress_weight = 8.0
    reward_idle_speed_threshold = 0.08
    reward_idle_weight = 8.0
    reward_goal_distance_weight = 0.50

    # Action decoding tie-break.
    # Gaussian policy outputs are continuous logits. Near-zero logits should map
    # to forward + neutral-yaw, not forward + max-negative-yaw.
    action_tie_break_epsilon = 1.0e-4

    # Reward weights. Goal-reaching must dominate static heading reward.
    reward_progress_weight = 50.0
    reward_goal_distance_delta_weight = 30.0
    reward_heading_alignment_weight = 0.10
    reward_heading_error_weight = 0.30
    reward_time_penalty = 0.08
    # Progressive time cost: later steps are slightly more expensive.
    reward_time_progressive_weight = 0.0
    # Replaced by conditional clear/wait/escape stop reward below.
    reward_stop_penalty = 0.0
    # Deprecated coarse dynamic-stop penalty. Use conditional dynamic hazard reward below.
    reward_dynamic_stop_weight = 0.0
    reward_action_rate_weight = 0.0
    # Soft high-frequency command smoothness regularization.
    reward_direction_switch_weight = 0.0
    reward_yaw_switch_weight = 0.0
    reward_command_delta_weight = 0.0
    # Penalize sustained turning, not only command switching.
    reward_yaw_magnitude_weight = 0.0
    reward_turn_without_progress_weight = 3.0
    reward_lateral_weight = 0.0
    reward_proximity_weight = 1.0
    reward_too_close_weight = 1.5
    reward_collision_weight = 10.0
    # Active-avoidance shaping.
    # These terms discourage conservative waiting in front of obstacles and
    # provide continuous dynamic-risk signals before actual collision.
    reward_blocked_idle_weight = 12.0
    reward_blocked_idle_speed_threshold = 0.12
    reward_front_block_x_min = 0.0
    reward_front_block_x_max = 2.0
    reward_front_block_y_abs = 0.85

    reward_ttc_weight = 4.0
    reward_ttc_threshold_s = 1.5
    reward_ttc_min_closing_speed = 0.05

    # Conditional dynamic hazard reward.
    # These terms are active only for dynamic obstacle scenarios.
    #
    # clear_state:
    #   no dynamic blocking risk -> stop/backward are bad.
    # wait_state:
    #   dynamic obstacle blocks robot-goal path, but robot is not on obstacle motion path
    #   -> stop is good, backward is bad.
    # escape_state:
    #   robot is on the moving obstacle path
    #   -> backward is good, stop/forward are bad.
    reward_dynamic_wait_stop_weight = 12.0
    reward_dynamic_wait_backward_penalty = 5.0
    reward_dynamic_escape_backward_weight = 16.0
    reward_dynamic_escape_stop_penalty = 12.0
    reward_dynamic_forward_into_hazard_penalty = 6.0
    reward_clear_stop_penalty = 10.0
    reward_clear_backward_penalty = 3.0

    dynamic_path_width = 0.85
    dynamic_path_min_along = 0.20
    dynamic_robot_path_width = 0.65
    dynamic_obstacle_road_margin = 0.20
    dynamic_escape_ttc_threshold_s = 2.0
    dynamic_escape_min_closing_speed = 0.05

    # Conditional straight-line shaping.
    # When the obstacle is not yet inside the local avoidance zone, the robot
    # should move toward the goal without premature side detours or yaw turns.
    # Once the obstacle enters the avoidance zone, these terms are disabled so
    # avoidance can dominate.
    reward_straight_clear_forward_weight = 4.0
    reward_straight_clear_lateral_penalty = 3.0
    reward_straight_clear_yaw_penalty = 2.0
    reward_straight_clear_centerline_weight = 0.4
    reward_straight_clear_x_min = 0.0
    reward_straight_clear_x_max = 2.2
    reward_straight_clear_y_abs = 1.0
    # Disable goal-driving / straight-line shaping when an obstacle blocks
    # the robot-goal corridor. This prevents the policy from being rewarded
    # for driving straight toward the goal while a static obstacle is still
    # between the robot and the goal.
    reward_goal_drive_disable_corridor_width = 1.05
    reward_goal_drive_disable_after_obstacle_margin = 0.40

    # SDF-style obstacle clearance zones.
    # clearance = center_distance - obstacle_radius - robot_safe_radius
    obstacle_avoidance_encourage_radius = 2.0
    obstacle_safety_radius = 0.85
    obstacle_avoidance_path_width = 0.95

    reward_avoidance_zone_lateral_weight = 3.0
    reward_avoidance_zone_progress_weight = 4.0
    reward_avoidance_zone_forward_blocked_penalty = 3.0
    reward_sdf_safety_weight = 4.0

    # Directional avoidance:
    # assuming base +y means left, obstacle at +y should be avoided by -y actions;
    # obstacle at -y should be avoided by +y actions.
    reward_directional_avoid_weight = 5.0
    reward_directional_wrong_side_penalty = 3.0
    reward_directional_min_obstacle_y = 0.15

    # Post-avoidance recovery:
    # after the robot has passed the obstacle, encourage returning to centerline
    # and re-aligning toward the goal.
    reward_recenter_after_obstacle_weight = 4.0
    reward_recenter_heading_weight = 1.5
    reward_recenter_action_weight = 5.0
    reward_recenter_wrong_action_penalty = 5.0
    reward_recenter_min_lateral_error = 0.15
    reward_recenter_after_x_margin = 0.35

    # E2E-style active navigation shaping.
    reward_goal_velocity_weight = 14.0
    reward_goal_velocity_max = 1.0
    reward_turn_without_progress_wz_threshold = 0.35
    reward_turn_without_progress_delta_threshold = 0.005
    reward_circling_weight = 4.0
    reward_circling_speed_threshold = 0.20
    reward_circling_wz_threshold = 0.45
    reward_out_of_road_weight = 16.0
    # Soft road-boundary shaping. This activates before hard out_of_road
    # termination and prevents lateral avoidance from becoming a road-exit policy.
    reward_road_edge_margin = 0.50
    reward_road_edge_soft_weight = 12.0
    reward_road_edge_action_weight = 5.0
    reward_road_edge_wrong_action_penalty = 6.0
    # Encourage safe forward progress when a static obstacle blocks the
    # robot-goal corridor but the robot is not yet in the close safety zone.
    # This prevents the policy from freezing in front of a visible obstacle.
    reward_static_blocked_forward_weight = 4.0
    reward_static_blocked_stop_penalty = 5.0
    reward_static_blocked_backward_penalty = 4.0
    reward_static_blocked_lateral_only_penalty = 1.5
    reward_static_blocked_min_clearance = 0.95
    # After passing the obstacle, explicitly recover goal-directed motion.
    # This prevents safe-but-stalled behavior after avoidance.
    reward_post_obstacle_forward_weight = 6.0
    reward_post_obstacle_goal_velocity_weight = 4.0
    reward_post_obstacle_stop_penalty = 6.0
    reward_post_obstacle_backward_penalty = 5.0
    reward_post_obstacle_lateral_only_penalty = 2.0
    reward_fall_weight = 10.0
    reward_reached_goal_weight = 220.0
    # Current stage reward profile. Use basic_abs to keep the clean base reward.
    # Dynamic-crossing shaping is now appended inside go2_avoidance_basic_reward.py.
    reward_profile = "basic_abs"

    # Evaluation success-definition controls.
    # These do not change collision, fall, hard out-of-road termination, or reward.
    # They only define whether a reached-goal episode is counted as success.
    success_road_tolerance_m = 0.0
    success_multi_dynamic_road_tolerance_m = 0.0
    success_ignore_out_of_road = False
    hard_road_tolerance_m = 0.0
    multi_dynamic_hard_road_tolerance_m = 0.0
    multi_dynamic_ignore_out_of_road_termination = False
    multi_dynamic_ignore_out_of_road_reward = False

    # Stage-B flexible reward profile.
    # These parameters are intentionally separate from the legacy full reward
    # so the next multi-dynamic experiment can be compared cleanly against
    # stage_b_basic.
    reward_stage_b_out_of_road_scale = 0.40
    reward_stage_b_goal_delta_scale = 1.15
    reward_stage_b_multi_proximity_weight = 1.0
    reward_stage_b_multi_risk_power = 2.0
    reward_stage_b_multi_front_penalty_weight = 0.80
    reward_stage_b_multi_rear_reward_weight = 0.45
    reward_stage_b_multi_side_scale = 0.40
    reward_stage_b_multi_path_corridor_width = 1.10
    reward_stage_b_multi_path_after_goal_margin = 0.50
    reward_stage_b_single_anchor_weight = 0.45
    reward_stage_b_single_anchor_path_bonus = 0.50

    # Dynamic crossing reward extension for basic_abs.
    # Time-aware front/rear crossing:
    # - if robot can safely arrive before the obstacle, allow front-side pass;
    # - if obstacle arrives first or is already moving away, prefer rear/passed-side pass;
    # - if timing is uncertain, avoid strong side bias and increase danger penalty.
    reward_dynamic_time_side_weight = 6.0
    reward_dynamic_time_side_approach_weight = 3.0
    reward_dynamic_wrong_side_penalty_weight = 4.0
    reward_dynamic_time_side_action_weight = 0.75
    reward_dynamic_wrong_side_action_penalty = 0.75

    dynamic_time_front_margin_s = 0.45
    dynamic_time_rear_margin_s = 0.25
    dynamic_time_min_robot_speed = 0.25
    dynamic_time_min_obstacle_speed = 0.05
    dynamic_time_corridor_width = 1.05
    dynamic_time_min_along = 0.20
    dynamic_time_road_margin = 0.25
    dynamic_time_target_y_abs = 0.85
    dynamic_time_step_scale = 0.04

    # Extra danger buffer for moving obstacles. This is intentionally wider
    # than the hard collision distance to encourage detours instead of grazing.
    reward_dynamic_danger_zone_weight = 6.0
    reward_dynamic_uncertain_danger_zone_weight = 4.0
    dynamic_danger_margin = 0.55
    dynamic_danger_penalty_power = 2.0
    dynamic_danger_path_only = True

    # Interaction-zone reward gating (2026-06 next experiment).
    # Avoidance decisions are only rewarded inside a 2m obstacle-centered
    # interaction region. Outside this region, the robot should keep goal
    # progress instead of drifting sideways too early.
    dynamic_interaction_radius = 2.0
    reward_far_goal_progress_weight = 2.0
    reward_far_lateral_action_penalty = 1.5
    reward_far_lateral_motion_penalty = 1.0

    # Soft near-danger penalty. This is not a hard done threshold; it strongly
    # discourages high-speed grazing when the robot is within 0.7m of obstacle.
    dynamic_near_danger_radius = 0.7
    reward_near_danger_weight = 8.0
    dynamic_near_danger_power = 2.0

    # Additional HiSAF functional scenarios (success/cold-start/new-task patch).
    # Scenario 6: robot starts close to a static obstacle and must first back out.
    static_danger_start_obstacle_x_min = 0.85
    static_danger_start_obstacle_x_max = 1.05
    static_danger_start_obstacle_y_abs = 0.12
    static_danger_start_radius = 1.00
    static_danger_escape_radius = 1.25
    reward_static_danger_backward_weight = 8.0
    reward_static_danger_distance_increase_weight = 10.0
    reward_static_danger_forward_penalty = 8.0
    reward_static_danger_stop_penalty = 4.0

    # Scenario 7: no obstacle, strict straight-line driving.
    strict_clear_road_half_width = 1.00
    reward_clear_straight_vx_weight = 6.0
    reward_clear_straight_center_weight = 4.0
    reward_clear_straight_lateral_action_penalty = 4.0
    reward_clear_straight_yaw_penalty = 2.0
    reward_clear_strict_road_penalty = 20.0

    # Scenario 8 / dynamic auxiliary reward:
    # compare left/right candidate paths by predicted circle overlap area.
    algo_risk_horizon_s = 2.0
    algo_risk_dt_s = 0.25
    algo_robot_radius = 0.50
    algo_candidate_lateral_speed = 1.0
    algo_risk_margin = 0.08
    reward_algo_low_risk_side_weight = 3.0
    reward_algo_high_risk_side_penalty = 2.0
    reward_algo_risk_difference_weight = 2.0


    # Encourage stop only near the goal; far-away stop is still penalized.
    goal_stop_radius = 0.5
    reward_goal_stop_weight = 8.0

    # Goal-hold success: entering the goal region is not enough.
    # The robot must slow down and hold near the goal for a short duration.
    goal_slow_radius = 1.5
    goal_hold_radius = 1.0
    goal_hold_speed_threshold = 0.15
    goal_hold_wz_threshold = 0.15
    goal_hold_steps_required = 25
    reward_goal_slow_weight = 1.0
    reward_goal_hold_weight = 2.0

    # BEV perception scaffold
    radar_bev_enabled = True
    radar_bev_grid_size = 16
    radar_bev_x_min = -2.0
    radar_bev_x_max = 2.0
    radar_bev_y_min = -2.0
    radar_bev_y_max = 2.0
    radar_bev_height_threshold = 0.1
    # Temporal BEV history register.
    # Each env step writes current BEV into a FIFO/ring buffer.
    # Model reads newest-first frames: [t, t-0.2, ..., t-2.2].
    radar_bev_history_len = 12
    radar_bev_history_interval_s = 0.2
    radar_bev_history_extra_margin = 20

    radar_bev_use_multimesh_raycaster = True
    radar_bev_fallback_to_scaffold = True
    radar_bev_obstacle_height = 0.7

    # Optional robot body velocity history register.
    # Disabled for the existing task to keep observation_space=3074 and preserve
    # old model/checkpoint compatibility.
    #
    # When enabled by Go2AvoidanceVelHistoryEnvCfg:
    #   observation = [BEV history 12*256, velocity history 12*3, waypoint 2]
    #   total dim   = 3072 + 36 + 2 = 3110
    radar_bev_velocity_history_enabled = False
    radar_bev_velocity_history_dim = 3
    radar_bev_velocity_vxy_scale = 2.0
    radar_bev_velocity_wz_scale = 1.0

    # Multi-moving obstacle scenarios. Obstacles follow task-level kinematic
    # trajectories. Obstacle-obstacle physical interaction is not used for task
    # logic; robot-obstacle collision is evaluated against all active obstacle
    # centers. This keeps multi-obstacle evaluation deterministic.
    multi_dynamic_enabled = False
    multi_dynamic_obstacle_count = 3
    multi_dynamic_spacing_x = 0.65
    # Randomize each obstacle's longitudinal placement around the template.
    # This prevents scenario-9/10 from becoming a fixed synchronized pattern.
    multi_dynamic_spacing_x_jitter = 0.30
    multi_dynamic_center_x_jitter = 0.25
    multi_dynamic_min_x_gap = 0.25
    multi_dynamic_speed_scale = 1.0
    multi_dynamic_random_mirror = True
    multi_dynamic_use_scaffold_bev = True

    # Termination
    termination_grace_steps = 60
    fall_height_threshold = 0.08

    # Debug
    debug_print = False
    debug_print_interval = 120
    debug_command_markers = False



@configclass
class Go2AvoidanceVelHistoryEnvCfg(Go2AvoidanceEnvCfg):
    """HiSAF avoidance task with robot body velocity history in observation.

    Observation layout:
        BEV history      : 12 * 16 * 16 = 3072
        velocity history : 12 * 3       = 36
        waypoint         : 2
        total            : 3110

    Velocity is [vx_body, vy_body, wz_body], normalized by cfg scales.
    """

    observation_space = 3110
    radar_bev_velocity_history_enabled = True


@configclass
class Go2AvoidanceDynamicTransferVelHistoryEnvCfg(Go2AvoidanceVelHistoryEnvCfg):
    """HiSAF DynamicTransfer evaluation task.

    This task keeps the VelHistory observation/action interface unchanged.
    It is intended for zero-shot transfer evaluation of the final model.

    Scenarios:
        11 : fast crossing obstacle
        12 : early crossing obstacle
        13 : late crossing obstacle
        14 : diagonal crossing obstacle
    """

    observation_space = 3110
    radar_bev_velocity_history_enabled = True

    force_scenario = -1
    enabled_scenarios = (
        SCENARIO_DYNAMIC_TRANSFER_FAST,
        SCENARIO_DYNAMIC_TRANSFER_EARLY,
        SCENARIO_DYNAMIC_TRANSFER_LATE,
        SCENARIO_DYNAMIC_TRANSFER_DIAGONAL,
    )


@configclass
class Go2AvoidanceMultiDynamicVelHistoryEnvCfg(Go2AvoidanceVelHistoryEnvCfg):
    """HiSAF multi-moving-obstacle evaluation task.

    Observation stays identical to Go2AvoidanceVelHistoryEnvCfg so the final
    velocity-token checkpoint can be evaluated zero-shot.

    Scenarios:
        9  : two simultaneous crossing obstacles
        10 : three simultaneous crossing obstacles
    """

    observation_space = 3110
    radar_bev_velocity_history_enabled = True

    multi_dynamic_enabled = True
    multi_dynamic_obstacle_count = 3
    radar_bev_use_multimesh_raycaster = False
    radar_bev_fallback_to_scaffold = True

    force_scenario = -1
    enabled_scenarios = (
        SCENARIO_MULTI_DYNAMIC_CROSSING_2,
        SCENARIO_MULTI_DYNAMIC_CROSSING_3,
    )


@configclass
class Go2AvoidanceStaticDangerStartEnvCfg(Go2AvoidanceEnvCfg):
    """Task alias: start close to a static obstacle and learn to back out first."""
    force_scenario = SCENARIO_STATIC_DANGER_START
    enabled_scenarios = (SCENARIO_STATIC_DANGER_START,)


@configclass
class Go2AvoidanceClearStraightStrictEnvCfg(Go2AvoidanceEnvCfg):
    """Task alias: no obstacle, strict straight-line driving."""
    force_scenario = SCENARIO_CLEAR_STRAIGHT_STRICT
    enabled_scenarios = (SCENARIO_CLEAR_STRAIGHT_STRICT,)


@configclass
class Go2AvoidanceDynamicAlgoRiskEnvCfg(Go2AvoidanceEnvCfg):
    """Task alias: dynamic crossing with algorithmic left/right risk reward."""
    force_scenario = SCENARIO_DYNAMIC_ALGO_RISK
    enabled_scenarios = (SCENARIO_DYNAMIC_ALGO_RISK,)


class Go2AvoidanceEnv(DirectRLEnv):
    cfg: Go2AvoidanceEnvCfg

    def __init__(self, cfg: Go2AvoidanceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)

        self.scenario_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.goal_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.obstacle_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.obstacle_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.obstacle_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.obstacle_spawn_timer = torch.zeros(self.num_envs, device=self.device)
        self.obstacle_radius_buf = torch.full(
            (self.num_envs,), float(self.cfg.obstacle_radius), device=self.device
        )

        self.multi_dynamic_enabled = bool(getattr(self.cfg, "multi_dynamic_enabled", False))
        self.multi_dynamic_obstacle_count = max(1, int(getattr(self.cfg, "multi_dynamic_obstacle_count", 1)))
        self.multi_dynamic_obstacle_count = min(self.multi_dynamic_obstacle_count, 3)

        self.multi_obstacle_pos_w = torch.zeros(
            self.num_envs, self.multi_dynamic_obstacle_count, 3, device=self.device
        )
        self.multi_obstacle_vel_w = torch.zeros_like(self.multi_obstacle_pos_w)
        self.multi_obstacle_speed_buf = torch.zeros(
            self.num_envs,
            self.multi_dynamic_obstacle_count,
            device=self.device,
        )
        self.multi_obstacle_x_offset_buf = torch.zeros(
            self.num_envs,
            self.multi_dynamic_obstacle_count,
            device=self.device,
        )
        self.multi_obstacle_active = torch.zeros(
            self.num_envs, self.multi_dynamic_obstacle_count, dtype=torch.bool, device=self.device
        )
        self.multi_obstacle_radius_buf = torch.full(
            (self.num_envs, self.multi_dynamic_obstacle_count),
            float(self.cfg.obstacle_radius),
            device=self.device,
        )
        self._set_multi_obstacles_far_away(self.robot._ALL_INDICES)


        self.command_dir_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.command_speed = torch.zeros(self.num_envs, 1, device=self.device)

        # Base/body-frame locomotion command [vx_b, vy_b, wz_b].
        #
        # locomotion_desired_command_w:
        #   instant target decoded from high-level action.
        #
        # locomotion_command_w:
        #   actually published/held command consumed by the locomotion prior.
        self.locomotion_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.locomotion_desired_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.locomotion_command_publish_timer = torch.zeros(self.num_envs, device=self.device)
        self.locomotion_last_published_direction_ids = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.locomotion_last_published_yaw_ids = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.locomotion_command_update_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Official IsaacLab JointPositionAction bridge.
        #
        # This reproduces manager-based Go2 flat locomotion action processing:
        #   raw_actions -> raw * 0.25 + default_joint_pos
        # and keeps raw_actions as the official "last_action" observation term.
        self.locomotion_action_bridge = Go2OfficialJointPositionActionBridge(
            robot=self.robot,
            num_envs=self.num_envs,
            device=self.device,
            scale=float(self.cfg.locomotion_action_scale),
            joint_names=[".*"],
            preserve_order=False,
            clip=None,
        )
        self.locomotion_last_action = self.locomotion_action_bridge.raw_actions
        self.locomotion_joint_pos_target = self.robot.data.default_joint_pos.clone()

        init_hisaf_metrics(self)

        # Iteration-level done/success counters. _get_dones() updates these;
        # go2_avoidance_metrics.py consumes and resets them once per PPO iteration.
        self.hisaf_done_count = 0.0
        self.hisaf_success_count = 0.0
        self.hisaf_collision_count = 0.0
        self.hisaf_out_of_road_count = 0.0
        self.hisaf_fall_count = 0.0
        self.hisaf_timeout_count = 0.0
        self.hisaf_goal_dist_done_sum = 0.0
        self.hisaf_episode_length_done_sum = 0.0

        # Cold-start history diagnostics.
        self.hisaf_cold_start_fill_count = 0.0
        self.hisaf_radar_pending_rate_last = 0.0


        self.selected_vx_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_vy_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_wz_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

        # Derived compatibility ids used by the existing reward terms.
        self.selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.selected_yaw_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_direction_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_selected_yaw_ids = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.raw_direction_switch_penalty = torch.zeros(self.num_envs, device=self.device)
        self.raw_yaw_switch_penalty = torch.zeros(self.num_envs, device=self.device)
        self.command_delta_penalty = torch.zeros(self.num_envs, device=self.device)
        self.prev_locomotion_target_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.selected_direction_onehot = torch.zeros(
            self.num_envs, int(self.cfg.direction_num_classes), device=self.device
        )
        self.selected_yaw_onehot = torch.zeros(
            self.num_envs, int(self.cfg.yaw_num_classes), device=self.device
        )

        bev_dim = int(self.cfg.radar_bev_grid_size) ** 2
        self.radar_bev_obs = torch.zeros(self.num_envs, bev_dim, device=self.device)

        # Temporal BEV ring buffer.
        # Buffer size is intentionally larger than the maximum requested lookback:
        #   interval_s * history_len / env_dt + extra_margin
        env_dt = float(self.cfg.sim.dt * self.cfg.decimation)
        interval_s = float(self.cfg.radar_bev_history_interval_s)
        history_len = int(self.cfg.radar_bev_history_len)
        extra_margin = int(self.cfg.radar_bev_history_extra_margin)

        self.radar_bev_history_len = history_len
        self.radar_bev_history_interval_steps = max(1, int(round(interval_s / max(env_dt, 1.0e-6))))
        self.radar_bev_history_buffer_size = (
            int(torch.ceil(torch.tensor(interval_s * history_len / max(env_dt, 1.0e-6))).item()) + extra_margin
        )

        self.radar_bev_frame_buffer = torch.zeros(
            self.num_envs,
            self.radar_bev_history_buffer_size,
            bev_dim,
            device=self.device,
        )
        self.radar_bev_write_index = 0
        self.radar_bev_history_reset_pending = torch.ones(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # Optional velocity-history register. It follows the same ring-buffer
        # schedule as BEV history, so velocity_i is aligned with BEV_i.
        self.radar_bev_velocity_history_enabled = bool(
            getattr(self.cfg, "radar_bev_velocity_history_enabled", False)
        ) or (os.environ.get("HISAF_VELOCITY_HISTORY_ENABLE", "0") == "1")
        self.radar_bev_velocity_history_dim = int(
            getattr(self.cfg, "radar_bev_velocity_history_dim", 3)
        )
        self.radar_bev_velocity_frame_buffer = torch.zeros(
            self.num_envs,
            self.radar_bev_history_buffer_size,
            self.radar_bev_velocity_history_dim,
            device=self.device,
        )
        self.radar_bev_velocity_obs = torch.zeros(
            self.num_envs,
            self.radar_bev_velocity_history_dim,
            device=self.device,
        )

        self.waypoint_pos_b = torch.zeros(self.num_envs, 2, device=self.device)
        self.waypoint_features = torch.zeros(self.num_envs, 2, device=self.device)

        self.last_robot_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.progress_buf = torch.zeros(self.num_envs, device=self.device)
        self.prev_goal_dist = torch.zeros(self.num_envs, device=self.device)
        self.goal_hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_holding_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.debug_step_counter = 0
        self._printed_loco_debug = False
        self._loco_debug_counter = 0
        self._force_forward_loco = os.environ.get('HISAF_FORCE_FORWARD_COMMAND', '0') == '1'
        self._debug_loco_enabled = os.environ.get('HISAF_LOCO_DEBUG', '0') == '1'
        self._strict_loco_load = os.environ.get('HISAF_STRICT_LOCO_LOAD', '0') == '1'
        self._debug_loco_every = max(1, int(os.environ.get('HISAF_LOCO_DEBUG_EVERY', '25')))
        self._debug_loco_max = max(1, int(os.environ.get('HISAF_LOCO_DEBUG_MAX', '200')))

        self.locomotion_policy = None
        self._load_locomotion_policy_if_needed()

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot

        self.obstacle = RigidObject(self.cfg.obstacle)
        self.scene.rigid_objects["obstacle"] = self.obstacle

        self.extra_obstacles = []
        if int(getattr(self.cfg, "multi_dynamic_obstacle_count", 1)) > 1:
            self.obstacle_1 = RigidObject(self.cfg.obstacle_1)
            self.scene.rigid_objects["obstacle_1"] = self.obstacle_1
            self.extra_obstacles.append(self.obstacle_1)
        if int(getattr(self.cfg, "multi_dynamic_obstacle_count", 1)) > 2:
            self.obstacle_2 = RigidObject(self.cfg.obstacle_2)
            self.scene.rigid_objects["obstacle_2"] = self.obstacle_2
            self.extra_obstacles.append(self.obstacle_2)

        self.height_scanner = MultiMeshRayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self.height_scanner
        self.reasan_lidar = MultiMeshRayCaster(self.cfg.reasan_lidar)
        self.scene.sensors["reasan_lidar"] = self.reasan_lidar

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _load_locomotion_policy_if_needed(self):
        mode = str(self.cfg.locomotion_mode)

        if mode == "joint_pd_stand":
            self.locomotion_policy = JointPDStandLocomotion()
            return

        if mode == "rsl_rl_checkpoint":
            policy_path = Path(str(self.cfg.locomotion_policy_path)).expanduser()
            if not policy_path.is_absolute():
                policy_path = Path.cwd() / policy_path
            try:
                self.locomotion_policy = RslRlGo2FlatLocomotion(policy_path=policy_path, device=self.device)
                print(f"[HiSAF] locomotion adapter loaded: mode={mode}, path={policy_path}")
            except Exception as exc:
                print(f"[HiSAF][WARN] failed to load RSL-RL locomotion policy {policy_path}: {exc}")
                self.locomotion_policy = JointPDStandLocomotion()
            return

        if mode != "official_jit":
            print(f"[HiSAF][WARN] Unsupported locomotion_mode={mode}; falling back to joint_pd_stand.")
            self.locomotion_policy = JointPDStandLocomotion()
            return

        policy_path = Path(str(self.cfg.locomotion_policy_path)).expanduser()
        if not policy_path.is_absolute():
            policy_path = Path.cwd() / policy_path

        try:
            self.locomotion_policy = IsaacLabOfficialGo2FlatLocomotion(policy_path=policy_path, device=self.device)
            print(f"[HiSAF] locomotion adapter loaded: mode={mode}, path={policy_path}")
        except Exception as exc:
            print(f"[HiSAF][WARN] failed to load locomotion policy {policy_path}: {exc}")
            self.locomotion_policy = JointPDStandLocomotion()

    def _get_yaw_from_quat_wxyz(self, quat_wxyz: torch.Tensor) -> torch.Tensor:
        w = quat_wxyz[:, 0]
        x = quat_wxyz[:, 1]
        y = quat_wxyz[:, 2]
        z = quat_wxyz[:, 3]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _yaw_to_quat_wxyz(self, yaw: torch.Tensor) -> torch.Tensor:
        quat = torch.zeros((yaw.shape[0], 4), device=self.device)
        half = 0.5 * yaw
        quat[:, 0] = torch.cos(half)
        quat[:, 3] = torch.sin(half)
        return quat

    def _world_xy_to_base_xy(self, vec_w_xy: torch.Tensor) -> torch.Tensor:
        yaw = self._get_yaw_from_quat_wxyz(self.robot.data.root_quat_w)
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        x_w = vec_w_xy[:, 0]
        y_w = vec_w_xy[:, 1]
        x_b = c * x_w + s * y_w
        y_b = -s * x_w + c * y_w
        return torch.stack([x_b, y_b], dim=-1)

    def _compute_goal_command(self):
        root_pos = self.robot.data.root_pos_w
        to_goal = self.goal_pos_w[:, :2] - root_pos[:, :2]
        dist = torch.norm(to_goal, dim=-1, keepdim=True).clamp_min(1.0e-6)
        self.command_dir_w[:] = to_goal / dist
        self.command_speed[:] = float(self.cfg.base_command_vx)

    def _get_vx_table(self) -> torch.Tensor:
        # ids: 0 -> backward, 1 -> zero, 2 -> forward
        return torch.tensor(
            [-float(self.cfg.max_command_vx), 0.0, float(self.cfg.max_command_vx)],
            device=self.device,
            dtype=torch.float32,
        )

    def _get_vy_table(self) -> torch.Tensor:
        # ids: 0 -> right/negative lateral, 1 -> zero, 2 -> left/positive lateral
        return torch.tensor(
            [-float(self.cfg.max_command_vy), 0.0, float(self.cfg.max_command_vy)],
            device=self.device,
            dtype=torch.float32,
        )

    def _get_yaw_table(self) -> torch.Tensor:
        # ids: 0 -> negative yaw, 1 -> zero yaw, 2 -> positive yaw
        return torch.tensor(
            [-float(self.cfg.max_command_wz), 0.0, float(self.cfg.max_command_wz)],
            device=self.device,
            dtype=torch.float32,
        )

    def _component_ids_to_direction_ids(self, vx_ids: torch.Tensor, vy_ids: torch.Tensor) -> torch.Tensor:
        """Convert 3x3 component classes to the old 9-way direction id.

        Old direction ids used by existing reward code:
            0: forward
            1: backward
            2: left
            3: right
            4: forward-left
            5: backward-left
            6: forward-right
            7: backward-right
            8: stop
        """
        vx_sign = vx_ids - 1  # 0,1,2 -> -1,0,+1
        vy_sign = vy_ids - 1

        direction_ids = torch.full_like(vx_ids, 8)

        forward = vx_sign > 0
        backward = vx_sign < 0
        left = vy_sign > 0
        right = vy_sign < 0
        zero_x = vx_sign == 0
        zero_y = vy_sign == 0

        direction_ids[forward & zero_y] = 0
        direction_ids[backward & zero_y] = 1
        direction_ids[zero_x & left] = 2
        direction_ids[zero_x & right] = 3
        direction_ids[forward & left] = 4
        direction_ids[backward & left] = 5
        direction_ids[forward & right] = 6
        direction_ids[backward & right] = 7
        direction_ids[zero_x & zero_y] = 8

        return direction_ids

    def _select_command_from_action(self):
        n_vx = int(self.cfg.vx_num_classes)
        n_vy = int(self.cfg.vy_num_classes)
        n_wz = int(self.cfg.yaw_num_classes)

        if n_vx != 3 or n_vy != 3 or n_wz != 3:
            raise RuntimeError(
                f"Expected vx/vy/wz classes to be 3/3/3, got {n_vx}/{n_vy}/{n_wz}"
            )

        vx_logits = self.actions[:, 0:3]
        vy_logits = self.actions[:, 3:6]
        wz_logits = self.actions[:, 6:9]

        # Tie-break:
        #   all-zero action -> forward vx, zero vy, zero wz.
        eps = float(self.cfg.action_tie_break_epsilon)

        vx_bias = torch.zeros((3,), device=self.device)
        vy_bias = torch.zeros((3,), device=self.device)
        wz_bias = torch.zeros((3,), device=self.device)

        vx_bias[2] = eps  # forward
        vy_bias[1] = eps  # no lateral
        wz_bias[1] = eps  # no yaw

        vx_ids = torch.argmax(vx_logits + vx_bias.unsqueeze(0), dim=-1)
        vy_ids = torch.argmax(vy_logits + vy_bias.unsqueeze(0), dim=-1)
        wz_ids = torch.argmax(wz_logits + wz_bias.unsqueeze(0), dim=-1)

        direction_ids = self._component_ids_to_direction_ids(vx_ids, vy_ids)
        yaw_ids = wz_ids

        self.selected_vx_ids[:] = vx_ids
        self.selected_vy_ids[:] = vy_ids
        self.selected_wz_ids[:] = wz_ids

        self.selected_direction_ids[:] = direction_ids
        self.selected_yaw_ids[:] = yaw_ids

        self.selected_direction_onehot.zero_()
        self.selected_direction_onehot.scatter_(1, direction_ids.unsqueeze(-1), 1.0)

        self.selected_yaw_onehot.zero_()
        self.selected_yaw_onehot.scatter_(1, yaw_ids.unsqueeze(-1), 1.0)

        return vx_ids, vy_ids, wz_ids, direction_ids, yaw_ids

    def _get_yaw_control_mode(self) -> str:
        """Return the current yaw-control mode with an env-var override.

        HISAF_YAW_CONTROL_MODE=goal_heading is the default for the next stage: the
        high-level model still outputs 9D logits, but wz execution is handled by a
        deterministic goal-heading controller for stability.
        """
        mode = os.environ.get("HISAF_YAW_CONTROL_MODE", str(self.cfg.yaw_control_mode)).strip().lower()
        aliases = {
            "goal": "goal_heading",
            "auto": "goal_heading",
            "auto_goal": "goal_heading",
            "goal_heading": "goal_heading",
            "policy": "policy",
            "model": "policy",
        }
        if mode not in aliases:
            raise RuntimeError(
                f"Unsupported HISAF_YAW_CONTROL_MODE/yaw_control_mode={mode!r}. "
                "Expected 'goal_heading' or 'policy'."
            )
        return aliases[mode]

    def _compute_goal_heading_wz(self) -> torch.Tensor:
        """Generate yaw-rate commands that turn the robot toward the goal.

        The controller uses the goal vector expressed in the robot base frame, so
        atan2(y, x) directly gives the heading error. It is intentionally clipped
        to cfg.goal_heading_wz_max to keep the low-level Go2 prior from spinning.
        """
        root_pos = self.robot.data.root_pos_w
        to_goal_w = self.goal_pos_w[:, :2] - root_pos[:, :2]
        goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)
        to_goal_b = self._world_xy_to_base_xy(to_goal_w)
        heading_error = torch.atan2(to_goal_b[:, 1], to_goal_b[:, 0])

        kp = float(self.cfg.goal_heading_wz_kp)
        max_wz = min(float(self.cfg.goal_heading_wz_max), float(self.cfg.max_command_wz))
        deadband = max(float(self.cfg.goal_heading_wz_deadband), 0.0)
        auto_wz = (kp * heading_error).clamp(-max_wz, max_wz)
        auto_wz = torch.where(torch.abs(heading_error) < deadband, torch.zeros_like(auto_wz), auto_wz)

        disable_radius = float(self.cfg.goal_heading_disable_radius)
        slow_radius = max(float(self.cfg.goal_heading_slow_radius), disable_radius + 1.0e-6)
        slow_scale = ((goal_dist - disable_radius) / (slow_radius - disable_radius)).clamp(0.0, 1.0)
        return auto_wz * slow_scale

    def _compute_locomotion_command(self):
        """Decode high-level action and publish a held/rate-limited locomotion command.

        Official manager-based locomotion uses a command manager:
        - low-level locomotion policy runs every env step, 50Hz here;
        - velocity command is held for a much longer resampling interval.

        This bridge mimics that shape:
        - high-level policy may produce logits every 20ms;
        - command is only refreshed when class changes or publish timer expires;
        - if class is unchanged, the previous command is held;
        - when changed, command transition is rate-limited.
        """
        self._compute_goal_command()

        dt = float(self.cfg.sim.dt * self.cfg.decimation)
        publish_interval = max(float(self.cfg.locomotion_command_publish_interval_s), dt)

        vx_ids, vy_ids, wz_ids, direction_ids, yaw_ids = self._select_command_from_action()
        vx_table = self._get_vx_table()
        vy_table = self._get_vy_table()
        yaw_table = self._get_yaw_table()

        target_cmd = torch.zeros_like(self.locomotion_command_w)
        target_cmd[:, 0] = vx_table[vx_ids]
        target_cmd[:, 1] = vy_table[vy_ids]

        yaw_control_mode = self._get_yaw_control_mode()
        if yaw_control_mode == "goal_heading":
            # Keep selected_wz_ids/selected_yaw_ids for diagnostics, but do not
            # allow the policy's yaw logits to directly spin the robot.
            target_cmd[:, 2] = self._compute_goal_heading_wz()
        else:
            target_cmd[:, 2] = yaw_table[wz_ids]

        self.locomotion_desired_command_w[:] = target_cmd

        # Evaluation-only safety clamp.
        #
        # This is intentionally controlled by env vars and defaults to OFF.
        # It is useful after training to distinguish "high-level strategy is
        # reasonable but too aggressive" from "model is not learning the task".
        if os.environ.get("HISAF_SAFE_EVAL_COMMAND", "0") == "1":
            max_vx = float(os.environ.get("HISAF_SAFE_EVAL_MAX_VX", "2.0"))
            max_vy = float(os.environ.get("HISAF_SAFE_EVAL_MAX_VY", "0.6"))
            max_wz = float(os.environ.get("HISAF_SAFE_EVAL_MAX_WZ", "0.8"))
            self.locomotion_desired_command_w[:, 0].clamp_(-max_vx, max_vx)
            self.locomotion_desired_command_w[:, 1].clamp_(-max_vy, max_vy)
            self.locomotion_desired_command_w[:, 2].clamp_(-max_wz, max_wz)

        # Soft regularization terms for training diagnostics/reward.
        self.raw_direction_switch_penalty[:] = (
            self.selected_direction_ids != self.prev_selected_direction_ids
        ).float()
        self.raw_yaw_switch_penalty[:] = (
            self.selected_yaw_ids != self.prev_selected_yaw_ids
        ).float()
        self.command_delta_penalty[:] = torch.norm(
            target_cmd - self.prev_locomotion_target_cmd, dim=-1
        )

        self.prev_selected_direction_ids[:] = self.selected_direction_ids
        self.prev_selected_yaw_ids[:] = self.selected_yaw_ids
        self.prev_locomotion_target_cmd[:] = target_cmd

        # Timer counts down each env step. When it reaches zero, command can be refreshed.
        self.locomotion_command_publish_timer -= dt
        timer_due = self.locomotion_command_publish_timer <= 0.0

        direction_changed = direction_ids != self.locomotion_last_published_direction_ids
        yaw_changed = yaw_ids != self.locomotion_last_published_yaw_ids
        if yaw_control_mode == "goal_heading":
            # In goal-heading mode, model yaw-class jitter should not force
            # command republishing because executed wz is algorithmic.
            class_changed = direction_changed
        else:
            class_changed = direction_changed | yaw_changed

        update_mask = timer_due.clone()
        if bool(self.cfg.locomotion_command_update_on_class_change):
            update_mask |= class_changed

        if not bool(self.cfg.locomotion_command_hold_if_class_unchanged):
            update_mask[:] = True

        delta_norm = torch.norm(target_cmd - self.locomotion_command_w, dim=-1)
        update_mask &= delta_norm > float(self.cfg.locomotion_command_deadband)

        self.locomotion_command_update_mask[:] = update_mask

        if torch.any(update_mask):
            current = self.locomotion_command_w[update_mask]
            desired = target_cmd[update_mask]

            if bool(self.cfg.locomotion_command_rate_limit):
                delta = desired - current

                # Rate limit per publish interval, not per physics substep.
                max_lin_delta = float(self.cfg.locomotion_command_max_lin_accel) * publish_interval
                max_ang_delta = float(self.cfg.locomotion_command_max_ang_accel) * publish_interval

                delta[:, 0] = delta[:, 0].clamp(-max_lin_delta, max_lin_delta)
                delta[:, 1] = delta[:, 1].clamp(-max_lin_delta, max_lin_delta)
                delta[:, 2] = delta[:, 2].clamp(-max_ang_delta, max_ang_delta)

                new_cmd = current + delta
            else:
                # Legacy low-pass smoothing, but only when command is actually published.
                alpha = float(self.cfg.command_smoothing_alpha)
                alpha = min(max(alpha, 0.0), 0.99)
                new_cmd = alpha * current + (1.0 - alpha) * desired

            self.locomotion_command_w[update_mask] = new_cmd
            self.locomotion_command_publish_timer[update_mask] = publish_interval
            self.locomotion_last_published_direction_ids[update_mask] = direction_ids[update_mask]
            self.locomotion_last_published_yaw_ids[update_mask] = yaw_ids[update_mask]

        if self._force_forward_loco:
            # Debug mode: bypass HiSAF policy action decoding and send a held
            # fixed forward command to the low-level locomotion policy.
            self.locomotion_command_w.zero_()
            self.locomotion_command_w[:, 0] = float(self.cfg.base_command_vx)
            self.locomotion_command_w[:, 1] = 0.0
            self.locomotion_command_w[:, 2] = 0.0

            # Keep debug fields consistent with the actual bypassed command.
            self.locomotion_desired_command_w[:] = self.locomotion_command_w
            self.selected_vx_ids[:] = 2
            self.selected_vy_ids[:] = 1
            self.selected_wz_ids[:] = 1
            self.selected_direction_ids[:] = 0
            self.selected_yaw_ids[:] = 1

            self.locomotion_command_publish_timer[:] = publish_interval
            self.locomotion_command_update_mask[:] = False
            if self._debug_loco_enabled and self._loco_debug_counter == 0:
                print("[HiSAF][LOCO_DEBUG] HISAF_FORCE_FORWARD_COMMAND active")

    def _compute_locomotion_policy_target(self):
        """Run low-level Go2 locomotion prior and build joint position targets.

        The bridge intentionally mirrors IsaacLab manager-based locomotion:

            observation:
                built by Go2FlatObsBuilder using official MDP observation order.

            action:
                RSL-RL raw 12D action.

            action processing:
                Go2OfficialJointPositionActionBridge reproduces IsaacLab
                JointPositionAction:
                    processed = raw * locomotion_action_scale + default_joint_pos

        Do not add custom scaling/clamping here unless the official Go2
        locomotion action config changes.
        """

        if self.locomotion_policy is None:
            self.locomotion_joint_pos_target[:] = self.robot.data.default_joint_pos
            self.locomotion_action_bridge.reset()
            return

        try:
            raw_action = self.locomotion_policy.act(
                robot=self.robot,
                locomotion_command_b=self.locomotion_command_w,
                last_action=self.locomotion_last_action,
            )
        except Exception as exc:
            if self._debug_loco_enabled:
                import traceback
                print(f"[HiSAF][WARN] locomotion adapter failed: {type(exc).__name__}: {exc}")
                traceback.print_exc()
            self.locomotion_joint_pos_target[:] = self.robot.data.default_joint_pos
            self.locomotion_action_bridge.reset()
            return

        expected_shape = self.locomotion_action_bridge.raw_actions.shape
        if raw_action.shape != expected_shape:
            if os.environ.get("HISAF_LOCO_DEBUG", "0") == "1":
                print(
                    "[HiSAF][WARN] locomotion action shape mismatch:",
                    tuple(raw_action.shape),
                    "expected:",
                    tuple(expected_shape),
                )
            self.locomotion_joint_pos_target[:] = self.robot.data.default_joint_pos
            self.locomotion_action_bridge.reset()
            return

        self.locomotion_joint_pos_target[:] = (
            self.locomotion_action_bridge.make_full_joint_position_target(raw_action)
        )

        if self._debug_loco_enabled and self._loco_debug_counter < self._debug_loco_max:
            if self._loco_debug_counter % self._debug_loco_every == 0:
                with torch.no_grad():
                    joint_delta = self.locomotion_joint_pos_target - self.robot.data.default_joint_pos
                    raw_absmax = float(raw_action.abs().max().detach().cpu())
                    proc_delta_absmax = float(joint_delta.abs().max().detach().cpu())

                    print("[HiSAF][LOCO_DEBUG]")
                    print("  step:", self._loco_debug_counter)
                    print("  locomotion_policy:", type(self.locomotion_policy).__name__)
                    print("  selected_vx_ids[0:8]:", self.selected_vx_ids[:8].detach().cpu().tolist())
                    print("  selected_vy_ids[0:8]:", self.selected_vy_ids[:8].detach().cpu().tolist())
                    print("  selected_wz_ids[0:8]:", self.selected_wz_ids[:8].detach().cpu().tolist())
                    print("  selected_direction_ids[0:8]:", self.selected_direction_ids[:8].detach().cpu().tolist())
                    print("  selected_yaw_ids[0:8]:", self.selected_yaw_ids[:8].detach().cpu().tolist())
                    print("  locomotion_command_mean:", self.locomotion_command_w.mean(dim=0).detach().cpu().tolist())
                    print("  locomotion_command_0:", self.locomotion_command_w[0].detach().cpu().tolist())
                    print("  locomotion_desired_command_0:", self.locomotion_desired_command_w[0].detach().cpu().tolist())
                    print("  locomotion_update_rate:", float(self.locomotion_command_update_mask.float().mean().detach().cpu()))
                    print("  locomotion_publish_timer_0:", float(self.locomotion_command_publish_timer[0].detach().cpu()))
                    print("  locomotion_action_raw_absmax:", raw_absmax)
                    print("  locomotion_action_absmax:", raw_absmax)
                    print("  locomotion_action_0:", raw_action[0].detach().cpu().tolist())
                    print("  joint_delta_absmax:", proc_delta_absmax)
                    print("  joint_target_0:", self.locomotion_joint_pos_target[0].detach().cpu().tolist())
                    print("  root_lin_vel_b_mean:", self.robot.data.root_lin_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_ang_vel_b_mean:", self.robot.data.root_ang_vel_b.mean(dim=0).detach().cpu().tolist())
                    print("  root_lin_vel_b_0:", self.robot.data.root_lin_vel_b[0].detach().cpu().tolist())
                    print("  root_ang_vel_b_0:", self.robot.data.root_ang_vel_b[0].detach().cpu().tolist())
                    print("  root_pos_w_0:", self.robot.data.root_pos_w[0].detach().cpu().tolist())

        self._loco_debug_counter += 1

    def _pre_physics_step(self, actions: torch.Tensor):
        """DirectRLEnv hook called once per policy step before physics substeps.

        IsaacLab DirectRLEnv requires this method to be implemented by the task.
        This method keeps the HiSAF high-level action path intact:

            high-level action logits
                -> 3x3x3 vx/vy/wz command decoding
                -> held/rate-limited locomotion command
                -> Go2 RSL-RL locomotion prior
                -> official-style JointPositionAction bridge
                -> joint position targets

        Debug modes:
            HISAF_DEBUG_POLICY_COMMAND=1
                writes fixed high-level logits into self.actions, but still goes
                through _select_command_from_action().

            HISAF_FORCE_FORWARD_COMMAND=1
                bypasses high-level command decoding inside
                _compute_locomotion_command(), but still runs the low-level
                locomotion prior and action bridge.
        """

        self.prev_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -10.0, 10.0)

        # Debug/probe mode:
        # Mimic a trained high-level policy by writing logits into the action tensor.
        # This does NOT bypass the avoidance action decoding path.
        if os.environ.get("HISAF_DEBUG_POLICY_COMMAND", "0") == "1":
            vx_id = int(os.environ.get("HISAF_DEBUG_VX_ID", "2"))
            vy_id = int(os.environ.get("HISAF_DEBUG_VY_ID", "1"))
            wz_id = int(os.environ.get("HISAF_DEBUG_WZ_ID", "1"))
            logit = float(os.environ.get("HISAF_DEBUG_LOGIT", "10.0"))

            vx_id = max(0, min(2, vx_id))
            vy_id = max(0, min(2, vy_id))
            wz_id = max(0, min(2, wz_id))

            self.actions.zero_()
            self.actions[:, vx_id] = logit
            self.actions[:, 3 + vy_id] = logit
            self.actions[:, 6 + wz_id] = logit

            if self._debug_loco_enabled and self._loco_debug_counter == 0:
                print(
                    "[HiSAF][LOCO_DEBUG] HISAF_DEBUG_POLICY_COMMAND active: "
                    f"vx_id={vx_id}, vy_id={vy_id}, wz_id={wz_id}, logit={logit}"
                )

        dt = self.cfg.sim.dt * self.cfg.decimation

        self._update_dynamic_obstacles(float(dt))

        self._compute_locomotion_command()
        self._compute_locomotion_policy_target()
        self._sync_obstacle_to_sim()

    def _apply_action(self):
        # Apply joint targets through the bridge so joint_ids/order stays tied to
        # the official JointPositionAction reproduction.
        self.locomotion_action_bridge.apply_full_target(self.locomotion_joint_pos_target)
        self.robot.write_data_to_sim()
        self._debug_print_step()

    def _build_waypoint_observation(self) -> torch.Tensor:
        """Build robot-base polar goal observation.

        Output:
            [distance_to_goal_norm, heading_error_norm]

        distance_to_goal_norm:
            clamp(distance / goal_x, 0, 1)

        heading_error_norm:
            atan2(goal_y_b, goal_x_b) / pi, in [-1, 1]
        """
        root_pos = self.robot.data.root_pos_w
        to_goal_w = self.goal_pos_w[:, :2] - root_pos[:, :2]
        waypoint_b = self._world_xy_to_base_xy(to_goal_w)
        self.waypoint_pos_b[:] = waypoint_b

        d_scale = max(float(self.cfg.goal_x), 1.0)
        dist = torch.norm(waypoint_b, dim=-1, keepdim=True)
        heading = torch.atan2(waypoint_b[:, 1:2], waypoint_b[:, 0:1]) / torch.pi

        self.waypoint_features[:, 0:1] = torch.clamp(dist / d_scale, 0.0, 1.0)
        self.waypoint_features[:, 1:2] = torch.clamp(heading, -1.0, 1.0)
        return self.waypoint_features


    def _build_radar_bev_scaffold_observation(self) -> torch.Tensor:
        """Fallback BEV occupancy from task-level obstacle positions."""
        grid_size = int(self.cfg.radar_bev_grid_size)
        x_min = float(self.cfg.radar_bev_x_min)
        x_max = float(self.cfg.radar_bev_x_max)
        y_min = float(self.cfg.radar_bev_y_min)
        y_max = float(self.cfg.radar_bev_y_max)

        xs = torch.linspace(x_min, x_max, grid_size, device=self.device)
        ys = torch.linspace(y_min, y_max, grid_size, device=self.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cell_centers = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

        root_pos = self.robot.data.root_pos_w

        # multi_dynamic_scaffold: rasterize all active moving obstacles into
        # the same 16x16 BEV used by the final velocity-token model.
        if bool(getattr(self, "multi_dynamic_enabled", False)) and hasattr(self, "multi_obstacle_pos_w"):
            multi_mask = self._multi_dynamic_scenario_mask()
            if torch.any(multi_mask):
                rel_w = self.multi_obstacle_pos_w[:, :, :2] - root_pos[:, None, :2]

                # _world_xy_to_base_xy expects [num_envs, 2]. MultiDynamic has
                # [num_envs, num_obstacles, 2], so rotate with an explicit
                # per-env broadcast instead of flattening env and obstacle dims.
                yaw = self._get_yaw_from_quat_wxyz(self.robot.data.root_quat_w)
                c = torch.cos(yaw).unsqueeze(-1)
                s = torch.sin(yaw).unsqueeze(-1)
                x_w = rel_w[..., 0]
                y_w = rel_w[..., 1]
                x_b = c * x_w + s * y_w
                y_b = -s * x_w + c * y_w
                rel_b = torch.stack([x_b, y_b], dim=-1)

                delta = cell_centers[None, None, :, :] - rel_b[:, :, None, :]
                dist = torch.norm(delta, dim=-1)
                occupied_by_radius = dist <= self.multi_obstacle_radius_buf[:, :, None]

                in_range_x = (rel_b[:, :, 0] >= x_min) & (rel_b[:, :, 0] <= x_max)
                in_range_y = (rel_b[:, :, 1] >= y_min) & (rel_b[:, :, 1] <= y_max)
                obstacle_in_range = in_range_x & in_range_y

                active = self.multi_obstacle_active & multi_mask[:, None]
                occupied = occupied_by_radius & active[:, :, None] & obstacle_in_range[:, :, None]
                self.radar_bev_obs[:] = occupied.any(dim=1).float()
                return self.radar_bev_obs

        rel_obstacle_w = self.obstacle_pos_w[:, :2] - root_pos[:, :2]
        rel_obstacle_b = self._world_xy_to_base_xy(rel_obstacle_w)

        delta = cell_centers.unsqueeze(0) - rel_obstacle_b.unsqueeze(1)
        dist = torch.norm(delta, dim=-1)

        occupied_by_radius = dist <= self.obstacle_radius_buf.unsqueeze(-1)
        avg_height = occupied_by_radius.float() * float(self.cfg.radar_bev_obstacle_height)
        occupied = avg_height > float(self.cfg.radar_bev_height_threshold)

        in_range_x = (rel_obstacle_b[:, 0] >= x_min) & (rel_obstacle_b[:, 0] <= x_max)
        in_range_y = (rel_obstacle_b[:, 1] >= y_min) & (rel_obstacle_b[:, 1] <= y_max)
        obstacle_in_range = (in_range_x & in_range_y).unsqueeze(-1)

        self.radar_bev_obs[:] = (occupied & obstacle_in_range).float()
        return self.radar_bev_obs


    def _build_radar_bev_multimesh_observation(self) -> torch.Tensor:
        """Build BEV occupancy from MultiMeshRayCaster ray_hits_w.

        The scanner is attached to the robot base with yaw-only orientation.
        Its grid pattern is configured to match radar_bev_grid_size x
        radar_bev_grid_size. For each downward ray:

            height_above_ground = hit_z - ground_z

        Then:
            occupied = height_above_ground > radar_bev_height_threshold

        Invalid / no-hit rays are treated as free.
        """
        if not hasattr(self, "height_scanner"):
            raise RuntimeError("height_scanner was not created")

        ray_hits_w = self.height_scanner.data.ray_hits_w

        if ray_hits_w is None:
            raise RuntimeError("height_scanner.data.ray_hits_w is None")

        # Expected shape: [num_envs, num_rays, 3]
        if ray_hits_w.ndim != 3 or ray_hits_w.shape[0] != self.num_envs or ray_hits_w.shape[-1] != 3:
            raise RuntimeError(f"unexpected ray_hits_w shape: {tuple(ray_hits_w.shape)}")

        grid_size = int(self.cfg.radar_bev_grid_size)
        expected_rays = grid_size * grid_size
        if ray_hits_w.shape[1] != expected_rays:
            raise RuntimeError(
                f"ray count mismatch: got {ray_hits_w.shape[1]}, expected {expected_rays}. "
                "Make GridPatternCfg resolution/size match radar_bev_grid_size."
            )

        hit_z = ray_hits_w[:, :, 2]
        finite = torch.isfinite(hit_z)

        # ray_hits_w is in world coordinates.
        # For flat ground, occupancy height is height above each env ground plane,
        # not distance below the sensor. This avoids marking the ground as occupied.
        ground_z = self.scene.env_origins[:, 2:3]
        height_above_ground = hit_z - ground_z
        height_above_ground = torch.where(finite, height_above_ground, torch.zeros_like(height_above_ground))

        occupied = height_above_ground > float(self.cfg.radar_bev_height_threshold)

        self.radar_bev_obs[:] = occupied.float()
        return self.radar_bev_obs


    def _build_radar_bev_observation(self) -> torch.Tensor:
        """Build radar-like BEV occupancy.

        Priority:
            1. MultiMeshRayCaster height grid
            2. fallback obstacle-position scaffold, if enabled
        """
        if bool(self.cfg.radar_bev_use_multimesh_raycaster):
            try:
                return self._build_radar_bev_multimesh_observation()
            except Exception as exc:
                if os.environ.get("HISAF_SENSOR_DEBUG", "0") == "1":
                    print(f"[HiSAF][WARN] MultiMeshRayCaster BEV failed: {exc}")
                if not bool(self.cfg.radar_bev_fallback_to_scaffold):
                    raise

        return self._build_radar_bev_scaffold_observation()


    def _build_robot_velocity_observation(self) -> torch.Tensor:
        """Return normalized body-frame robot velocity [vx, vy, wz].

        IsaacLab ArticulationData exposes root link velocity in the base frame
        as root_link_lin_vel_b and root_link_ang_vel_b. These are aligned with
        the robot-centric BEV frame. Older local IsaacLab builds may expose
        root_lin_vel_b/root_ang_vel_b aliases, so we fall back to those.
        """
        lin_b = getattr(self.robot.data, "root_link_lin_vel_b", None)
        if lin_b is None:
            lin_b = getattr(self.robot.data, "root_lin_vel_b")

        ang_b = getattr(self.robot.data, "root_link_ang_vel_b", None)
        if ang_b is None:
            ang_b = getattr(self.robot.data, "root_ang_vel_b")

        vx_vy = lin_b[:, :2]
        wz = ang_b[:, 2:3]

        vxy_scale = max(float(getattr(self.cfg, "radar_bev_velocity_vxy_scale", 2.0)), 1.0e-6)
        wz_scale = max(float(getattr(self.cfg, "radar_bev_velocity_wz_scale", 1.0)), 1.0e-6)

        vel = torch.cat(
            [
                torch.clamp(vx_vy / vxy_scale, min=-1.0, max=1.0),
                torch.clamp(wz / wz_scale, min=-1.0, max=1.0),
            ],
            dim=-1,
        )
        self.radar_bev_velocity_obs[:] = vel
        return self.radar_bev_velocity_obs

    def _update_radar_bev_velocity_history(self, current_vel: torch.Tensor):
        """Write velocity features to the same temporal slot as current BEV."""
        self.radar_bev_velocity_frame_buffer[:, self.radar_bev_write_index, :] = current_vel

    def _get_radar_bev_velocity_history_flat(self) -> torch.Tensor:
        """Return velocity history aligned with _get_radar_bev_history_flat()."""
        history_len = int(self.radar_bev_history_len)
        interval_steps = int(self.radar_bev_history_interval_steps)
        buffer_size = int(self.radar_bev_history_buffer_size)

        offsets = torch.arange(history_len, device=self.device, dtype=torch.long) * interval_steps
        read_indices = (int(self.radar_bev_write_index) - 1 - offsets) % buffer_size

        history = self.radar_bev_velocity_frame_buffer[:, read_indices, :]
        return history.reshape(self.num_envs, history_len * self.radar_bev_velocity_history_dim)


    def _reset_radar_bev_history(self, env_ids: torch.Tensor):
        """Mark selected envs so their temporal BEV/velocity buffers are filled on next observation."""
        self.radar_bev_history_reset_pending[env_ids] = True
        if hasattr(self, "radar_bev_velocity_frame_buffer"):
            self.radar_bev_velocity_frame_buffer[env_ids] = 0.0
        if hasattr(self, "radar_bev_velocity_obs"):
            self.radar_bev_velocity_obs[env_ids] = 0.0

    def _update_radar_bev_history(self, current_bev: torch.Tensor):
        """Write current BEV and optional robot velocity into temporal ring buffers.

        The register stores every env step. Historical frames are read by time
        offsets, e.g. [0, 10, 20, 30] steps for 0.2s interval at 0.02s env dt.
        If velocity history is enabled, velocity is written to the same slot as
        the current BEV before the shared write index advances.
        """
        if current_bev.shape[0] != self.num_envs:
            raise RuntimeError(
                f"current_bev batch mismatch: got {current_bev.shape[0]}, expected {self.num_envs}"
            )

        current_vel = None
        if self.radar_bev_velocity_history_enabled:
            current_vel = self._build_robot_velocity_observation()

        pending = self.radar_bev_history_reset_pending
        if hasattr(self, "hisaf_radar_pending_rate_last"):
            self.hisaf_radar_pending_rate_last = float(pending.float().mean().detach().cpu().item())
        if torch.any(pending):
            if hasattr(self, "hisaf_cold_start_fill_count"):
                self.hisaf_cold_start_fill_count += float(pending.float().sum().detach().cpu().item())
            # Fill the entire per-env ring with the first valid current frame.
            # This avoids fake motion from all-zero history immediately after reset.
            self.radar_bev_frame_buffer[pending, :, :] = current_bev[pending].unsqueeze(1)
            if current_vel is not None:
                self.radar_bev_velocity_frame_buffer[pending, :, :] = current_vel[pending].unsqueeze(1)
            self.radar_bev_history_reset_pending[pending] = False

        self.radar_bev_frame_buffer[:, self.radar_bev_write_index, :] = current_bev
        if current_vel is not None:
            self._update_radar_bev_velocity_history(current_vel)

        self.radar_bev_write_index = (self.radar_bev_write_index + 1) % self.radar_bev_history_buffer_size

    def _get_radar_bev_history_flat(self) -> torch.Tensor:
        """Return newest-first BEV history flattened as [num_envs, history_len * bev_dim]."""
        history_len = int(self.radar_bev_history_len)
        interval_steps = int(self.radar_bev_history_interval_steps)
        buffer_size = int(self.radar_bev_history_buffer_size)

        offsets = torch.arange(history_len, device=self.device, dtype=torch.long) * interval_steps
        read_indices = (int(self.radar_bev_write_index) - 1 - offsets) % buffer_size

        # [num_envs, history_len, bev_dim]
        history = self.radar_bev_frame_buffer[:, read_indices, :]
        return history.reshape(self.num_envs, history_len * history.shape[-1])


    def _get_observations(self) -> dict:
        current_bev = self._build_radar_bev_observation()
        self._update_radar_bev_history(current_bev)

        obs_parts = [self._get_radar_bev_history_flat()]
        if self.radar_bev_velocity_history_enabled:
            obs_parts.append(self._get_radar_bev_velocity_history_flat())
        obs_parts.append(self._build_waypoint_observation())

        obs = torch.cat(obs_parts, dim=-1)
        return {"policy": obs}


    def _get_rewards(self) -> torch.Tensor:
        reward_profile = str(getattr(self.cfg, "reward_profile", "full"))
        if reward_profile in (
            "stage_b_flexible_single_anchor",
            "multidynamic_flexible_single_anchor",
            "stage_b_flexible",
        ):
            reward = compute_multidynamic_stage_b_flexible_single_anchor_reward(self)
            update_hisaf_metrics(self, reward)
            return reward

        if reward_profile in ("stage_b_basic", "multidynamic_basic", "multidynamic_stage_b_basic"):
            reward = compute_multidynamic_stage_b_basic_reward(self)
            update_hisaf_metrics(self, reward)
            return reward

        if reward_profile == "basic_abs":
            reward = compute_basic_abs_reward(self)
            update_hisaf_metrics(self, reward)
            return reward

        root_pos = self.robot.data.root_pos_w

        self._compute_goal_command()

        to_goal_w = self.goal_pos_w[:, :2] - root_pos[:, :2]
        goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

        movement = root_pos[:, :2] - self.last_robot_pos_w[:, :2]
        progress = torch.sum(movement * self.command_dir_w, dim=-1)

        # Dense distance shaping: positive when distance to goal decreases.
        # This is the main anti-idling reward.
        goal_dist_delta = self.prev_goal_dist - goal_dist

        self.last_robot_pos_w[:] = root_pos
        self.prev_goal_dist[:] = goal_dist
        self.progress_buf += progress

        dist_to_obstacle = torch.norm((self.obstacle_pos_w - root_pos)[:, :2], dim=-1)
        is_baseline = self.scenario_ids == SCENARIO_BASELINE
        obstacle_considered = (~is_baseline) & self.obstacle_active
        logical_radius = self.obstacle_radius_buf
        obstacle_clearance = dist_to_obstacle - logical_radius - float(self.cfg.robot_safe_radius)
        collision_distance = logical_radius + float(self.cfg.robot_safe_radius) * 0.5

        collision = obstacle_considered & (dist_to_obstacle < collision_distance)
        if bool(getattr(self, "multi_dynamic_enabled", False)):
            collision = collision | self._compute_multi_dynamic_collision(root_pos)
        too_close_dist = logical_radius + float(self.cfg.safety_margin) + float(self.cfg.robot_safe_radius)
        too_close = obstacle_considered & (dist_to_obstacle < too_close_dist)

        local_y = root_pos[:, 1] - self.scene.env_origins[:, 1]
        out_of_road = torch.abs(local_y) > self.cfg.road_width * 0.5
        strict_clear = self.scenario_ids == SCENARIO_CLEAR_STRAIGHT_STRICT
        strict_out_of_road = torch.abs(local_y) > float(self.cfg.strict_clear_road_half_width)
        out_of_road = torch.where(strict_clear, strict_out_of_road, out_of_road)

        speed_xy = torch.norm(self.robot.data.root_lin_vel_w[:, :2], dim=-1)
        current_cmd = self.locomotion_command_w
        yaw_magnitude_penalty = torch.abs(current_cmd[:, 2]) / max(float(self.cfg.max_command_wz), 1.0e-6)
        cmd_speed_xy = torch.norm(current_cmd[:, :2], dim=-1)

        inside_goal_slow = goal_dist < float(self.cfg.goal_slow_radius)
        inside_goal_hold = goal_dist < float(self.cfg.goal_hold_radius)
        low_goal_speed = speed_xy < float(self.cfg.goal_hold_speed_threshold)
        low_goal_yaw = torch.abs(current_cmd[:, 2]) < float(self.cfg.goal_hold_wz_threshold)
        goal_holding = inside_goal_hold & low_goal_speed & low_goal_yaw

        self.goal_hold_steps[:] = torch.where(
            goal_holding,
            self.goal_hold_steps + 1,
            torch.zeros_like(self.goal_hold_steps),
        )
        self.goal_holding_buf[:] = goal_holding
        reached_goal = goal_dist < float(self.cfg.reached_goal_radius)

        fall_down = root_pos[:, 2] < self.cfg.fall_height_threshold

        action_rate = torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)
        lateral_penalty = torch.square(local_y)
        goal_slow_reward = inside_goal_slow.float() * (
            1.0 - torch.clamp(speed_xy / max(float(self.cfg.goal_hold_speed_threshold), 1.0e-6), 0.0, 1.0)
        )
        goal_hold_reward = goal_holding.float()


        safe_dist = logical_radius + float(self.cfg.safety_margin) + float(self.cfg.robot_safe_radius) + 0.3
        proximity_penalty = torch.clamp(safe_dist - dist_to_obstacle, min=0.0) / safe_dist.clamp_min(1.0e-6)
        proximity_penalty = proximity_penalty * obstacle_considered.float()

        # Penalize safe but useless waiting. This specifically targets the
        # observed failure mode where the robot stays still in front of a static
        # obstacle instead of committing to a detour and reaching the goal.
        idle_penalty = (speed_xy < float(self.cfg.reward_idle_speed_threshold)).float()
        idle_penalty = idle_penalty * (~reached_goal).float()

        no_progress_penalty = (progress < float(self.cfg.reward_no_progress_threshold)).float()
        no_progress_penalty = no_progress_penalty * (~reached_goal).float()

        to_goal_b = self._world_xy_to_base_xy(to_goal_w)
        heading_error = torch.atan2(to_goal_b[:, 1], to_goal_b[:, 0])
        heading_alignment = torch.cos(heading_error)
        heading_error_penalty = torch.abs(heading_error) / torch.pi

        stop_id = int(self.cfg.direction_num_classes) - 1
        stop_selected = self.selected_direction_ids == stop_id
        is_dynamic_scenario = (
            (self.scenario_ids == SCENARIO_DYNAMIC_CROSSING)
            | (self.scenario_ids == SCENARIO_DYNAMIC_LEFT)
            | (self.scenario_ids == SCENARIO_DYNAMIC_RIGHT)
            | (self.scenario_ids == SCENARIO_DYNAMIC_ALGO_RISK)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_FAST)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_EARLY)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_LATE)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_DIAGONAL)
        )
        dynamic_stop_penalty = stop_selected.float() * is_dynamic_scenario.float()
        near_goal_for_stop = goal_dist < float(self.cfg.goal_stop_radius)
        goal_stop_bonus = stop_selected.float() * near_goal_for_stop.float()

        # Dynamic hazard state:
        # This conditional reward is active only for dynamic obstacle scenarios.
        #
        # escape_state:
        #   dynamic obstacle blocks robot-goal path and robot is on the obstacle motion path
        #   -> backward is encouraged, stop/forward are penalized.
        #
        # wait_state:
        #   dynamic obstacle blocks robot-goal path, but robot is already outside obstacle motion path
        #   -> stop is encouraged, backward is penalized.
        #
        # clear_state:
        #   no active dynamic blocking risk, or obstacle has left road
        #   -> stop/backward are penalized away from goal.
        rel_pos_xy = (self.obstacle_pos_w - root_pos)[:, :2]
        rel_vel_xy = self.obstacle_vel_w[:, :2] - self.robot.data.root_lin_vel_w[:, :2]
        rel_dist = torch.norm(rel_pos_xy, dim=-1).clamp_min(1.0e-6)
        closing_speed = -torch.sum(rel_pos_xy * rel_vel_xy, dim=-1) / rel_dist
        ttc = rel_dist / closing_speed.clamp_min(1.0e-6)

        ttc_risk = (
            obstacle_considered
            & is_dynamic_scenario
            & (closing_speed > float(self.cfg.reward_ttc_min_closing_speed))
            & (ttc < float(self.cfg.reward_ttc_threshold_s))
        )
        ttc_penalty = (
            torch.clamp(float(self.cfg.reward_ttc_threshold_s) - ttc, min=0.0)
            / max(float(self.cfg.reward_ttc_threshold_s), 1.0e-6)
        ) * ttc_risk.float()

        obstacle_local_y = self.obstacle_pos_w[:, 1] - self.scene.env_origins[:, 1]
        dynamic_obstacle_in_road = (
            is_dynamic_scenario
            & self.obstacle_active
            & (
                torch.abs(obstacle_local_y)
                <= float(self.cfg.road_width) * 0.5 + float(self.cfg.dynamic_obstacle_road_margin)
            )
        )

        # Is the obstacle between robot and goal along the robot-goal corridor?
        goal_dir_for_path = to_goal_w / goal_dist.unsqueeze(-1).clamp_min(1.0e-6)
        obstacle_along_goal = torch.sum(rel_pos_xy * goal_dir_for_path, dim=-1)
        obstacle_lateral_vec = rel_pos_xy - obstacle_along_goal.unsqueeze(-1) * goal_dir_for_path
        obstacle_lateral_to_goal_path = torch.norm(obstacle_lateral_vec, dim=-1)

        dynamic_path_blocked = (
            obstacle_considered
            & is_dynamic_scenario
            & dynamic_obstacle_in_road
            & (obstacle_along_goal > float(self.cfg.dynamic_path_min_along))
            & (obstacle_along_goal < goal_dist)
            & (obstacle_lateral_to_goal_path < float(self.cfg.dynamic_path_width))
        )

        # Is the robot on the moving obstacle's path?
        obstacle_vel_xy = self.obstacle_vel_w[:, :2]
        obstacle_speed = torch.norm(obstacle_vel_xy, dim=-1).clamp_min(1.0e-6)
        obstacle_vel_dir = obstacle_vel_xy / obstacle_speed.unsqueeze(-1)

        robot_from_obstacle = root_pos[:, :2] - self.obstacle_pos_w[:, :2]
        # 2D cross-product magnitude = perpendicular distance to obstacle motion line.
        robot_to_obstacle_motion_line_dist = torch.abs(
            robot_from_obstacle[:, 0] * obstacle_vel_dir[:, 1]
            - robot_from_obstacle[:, 1] * obstacle_vel_dir[:, 0]
        )

        robot_on_obstacle_path = (
            dynamic_path_blocked
            & (obstacle_speed > float(self.cfg.dynamic_escape_min_closing_speed))
            & (robot_to_obstacle_motion_line_dist < float(self.cfg.dynamic_robot_path_width))
            & (closing_speed > float(self.cfg.dynamic_escape_min_closing_speed))
            & (ttc < float(self.cfg.dynamic_escape_ttc_threshold_s))
        )

        dynamic_escape_state = dynamic_path_blocked & robot_on_obstacle_path
        dynamic_wait_state = dynamic_path_blocked & (~robot_on_obstacle_path)

        clear_state = (
            (~is_dynamic_scenario)
            | (~dynamic_obstacle_in_road)
            | (~dynamic_path_blocked)
        )

        backward_selected = (
            (self.selected_direction_ids == 1)
            | (self.selected_direction_ids == 5)
            | (self.selected_direction_ids == 7)
        )
        forward_selected = (
            (self.selected_direction_ids == 0)
            | (self.selected_direction_ids == 4)
            | (self.selected_direction_ids == 6)
        )

        far_from_goal_for_action_shaping = ~near_goal_for_stop

        dynamic_wait_stop_reward = (
            dynamic_wait_state & stop_selected & far_from_goal_for_action_shaping
        ).float()
        dynamic_wait_backward_penalty = (
            dynamic_wait_state & backward_selected & far_from_goal_for_action_shaping
        ).float()

        dynamic_escape_backward_reward = (
            dynamic_escape_state & backward_selected & far_from_goal_for_action_shaping
        ).float()
        dynamic_escape_stop_penalty = (
            dynamic_escape_state & stop_selected & far_from_goal_for_action_shaping
        ).float()
        dynamic_forward_into_hazard_penalty = (
            dynamic_escape_state & forward_selected & far_from_goal_for_action_shaping
        ).float()

        # Smooth dynamic escape risk.
        # This augments the hard dynamic_escape_state with a continuous risk score,
        # so backward receives gradually stronger credit as TTC/clearance risk rises.
        dynamic_path_block_score = torch.clamp(
            1.0 - obstacle_lateral_to_goal_path / max(float(self.cfg.dynamic_path_width), 1.0e-6),
            min=0.0,
            max=1.0,
        )
        dynamic_motion_path_score = torch.clamp(
            1.0
            - robot_to_obstacle_motion_line_dist
            / max(float(self.cfg.dynamic_robot_path_width), 1.0e-6),
            min=0.0,
            max=1.0,
        )
        dynamic_ttc_score = torch.clamp(
            (float(self.cfg.dynamic_escape_ttc_threshold_s) - ttc)
            / max(float(self.cfg.dynamic_escape_ttc_threshold_s), 1.0e-6),
            min=0.0,
            max=1.0,
        )
        dynamic_clearance_risk_score = torch.clamp(
            (float(self.cfg.obstacle_avoidance_encourage_radius) - obstacle_clearance)
            / max(float(self.cfg.obstacle_avoidance_encourage_radius), 1.0e-6),
            min=0.0,
            max=1.0,
        )
        dynamic_escape_risk = (
            obstacle_considered.float()
            * is_dynamic_scenario.float()
            * dynamic_obstacle_in_road.float()
            * dynamic_path_block_score
            * dynamic_motion_path_score
            * dynamic_ttc_score
            * dynamic_clearance_risk_score
            * far_from_goal_for_action_shaping.float()
        )

        dynamic_escape_backward_reward = torch.maximum(
            dynamic_escape_backward_reward,
            dynamic_escape_risk * backward_selected.float(),
        )
        dynamic_escape_stop_penalty = torch.maximum(
            dynamic_escape_stop_penalty,
            dynamic_escape_risk * stop_selected.float(),
        )
        dynamic_forward_into_hazard_penalty = torch.maximum(
            dynamic_forward_into_hazard_penalty,
            dynamic_escape_risk * forward_selected.float(),
        )

        clear_stop_penalty = (
            clear_state & stop_selected & far_from_goal_for_action_shaping
        ).float()
        clear_backward_penalty = (
            clear_state & backward_selected & far_from_goal_for_action_shaping
        ).float()

        # Blocked-idle penalty:
        # In static/clear situations, waiting in front of an obstacle is bad.
        # In dynamic wait_state, stop is intentionally allowed/encouraged.
        rel_obstacle_b = self._world_xy_to_base_xy((self.obstacle_pos_w - root_pos)[:, :2])
        front_blocked = (
            obstacle_considered
            & (rel_obstacle_b[:, 0] > float(self.cfg.reward_front_block_x_min))
            & (rel_obstacle_b[:, 0] < float(self.cfg.reward_front_block_x_max))
            & (torch.abs(rel_obstacle_b[:, 1]) < float(self.cfg.reward_front_block_y_abs))
        )
        blocked_idle = (
            front_blocked
            & (~near_goal_for_stop)
            & (~dynamic_wait_state)
            & ((speed_xy < float(self.cfg.reward_blocked_idle_speed_threshold)) | stop_selected)
        )
        blocked_idle_penalty = blocked_idle.float()

        # SDF / distance-zone navigation shaping.
        #
        # Far from obstacle:
        #   encourage pure forward, neutral yaw, and centerline.
        #
        # Avoidance zone:
        #   if obstacle blocks the robot-goal corridor, allow/encourage detour.
        #   Directional rule:
        #     obstacle at base +y -> avoid toward base -y
        #     obstacle at base -y -> avoid toward base +y
        #
        # After passing obstacle:
        #   encourage returning to centerline and re-aligning to goal.
        avoidance_path_blocked = (
            obstacle_considered
            & self.obstacle_active
            & (obstacle_along_goal > float(self.cfg.dynamic_path_min_along))
            & (obstacle_along_goal < goal_dist)
            & (obstacle_lateral_to_goal_path < float(self.cfg.obstacle_avoidance_path_width))
        )

        # Goal-drive gating:
        # If an obstacle lies in the robot-goal corridor, disable straight-line
        # goal-driving shaping over the whole blocked x-path, not only inside
        # the near-obstacle clearance radius. Keep progress / distance-delta
        # rewards active so the robot still learns to reach the goal by detour.
        goal_drive_blocked_by_obstacle = (
            obstacle_considered
            & self.obstacle_active
            & (~near_goal_for_stop)
            & (obstacle_along_goal > -float(self.cfg.reward_goal_drive_disable_after_obstacle_margin))
            & (obstacle_along_goal < goal_dist)
            & (obstacle_lateral_to_goal_path < float(self.cfg.reward_goal_drive_disable_corridor_width))
        )
        goal_drive_allowed = ~goal_drive_blocked_by_obstacle

        obstacle_in_avoidance_zone = (
            obstacle_considered
            & self.obstacle_active
            & avoidance_path_blocked
            & (obstacle_clearance <= float(self.cfg.obstacle_avoidance_encourage_radius))
            & (obstacle_clearance > float(self.cfg.obstacle_safety_radius))
        )

        obstacle_in_safety_zone = (
            obstacle_considered
            & self.obstacle_active
            & (obstacle_clearance <= float(self.cfg.obstacle_safety_radius))
        )

        no_path_block_or_far = (
            (~obstacle_considered)
            | (~avoidance_path_blocked)
        )

        straight_clear_state = (
            (~near_goal_for_stop)
            & (~dynamic_wait_state)
            & (~dynamic_escape_state)
            & no_path_block_or_far
            & goal_drive_allowed
        )

        pure_forward_selected = self.selected_direction_ids == 0

        avoid_left_selected = (
            (self.selected_direction_ids == 2)
            | (self.selected_direction_ids == 4)
            | (self.selected_direction_ids == 5)
        )
        avoid_right_selected = (
            (self.selected_direction_ids == 3)
            | (self.selected_direction_ids == 6)
            | (self.selected_direction_ids == 7)
        )
        lateral_or_diagonal_selected = avoid_left_selected | avoid_right_selected

        # Road-edge safety shaping.
        # local_y > 0 means robot is near the left road edge; reward -y recovery.
        # local_y < 0 means robot is near the right road edge; reward +y recovery.
        road_half_width = float(self.cfg.road_width) * 0.5
        road_edge_margin = max(float(self.cfg.reward_road_edge_margin), 1.0e-6)
        road_edge_start = road_half_width - road_edge_margin

        road_edge_excess = torch.clamp(torch.abs(local_y) - road_edge_start, min=0.0) / road_edge_margin
        road_edge_soft_penalty = torch.square(torch.clamp(road_edge_excess, min=0.0, max=2.0))

        near_left_road_edge = local_y > road_edge_start
        near_right_road_edge = local_y < -road_edge_start
        near_road_edge = near_left_road_edge | near_right_road_edge

        road_edge_recover_action_reward = (
            (near_left_road_edge & avoid_right_selected)
            | (near_right_road_edge & avoid_left_selected)
        ).float()

        road_edge_wrong_action_penalty_term = (
            (near_left_road_edge & avoid_left_selected)
            | (near_right_road_edge & avoid_right_selected)
        ).float()

        yaw_non_neutral_selected = self.selected_yaw_ids != (int(self.cfg.yaw_num_classes) // 2)

        straight_clear_forward_reward = (
            straight_clear_state & pure_forward_selected
        ).float()
        straight_clear_lateral_penalty = (
            straight_clear_state & lateral_or_diagonal_selected
        ).float()
        straight_clear_yaw_penalty = (
            straight_clear_state & yaw_non_neutral_selected
        ).float()
        straight_clear_centerline_penalty = straight_clear_state.float() * torch.square(local_y)

        avoidance_zone_state = (
            (~near_goal_for_stop)
            & (~dynamic_wait_state)
            & (~dynamic_escape_state)
            & obstacle_in_avoidance_zone
        )

        avoidance_zone_lateral_reward = (
            avoidance_zone_state & lateral_or_diagonal_selected
        ).float()

        avoidance_zone_progress_reward = (
            avoidance_zone_state.float()
            * torch.clamp(goal_dist_delta / 0.02, min=0.0, max=1.0)
        )

        avoidance_zone_forward_blocked_penalty = (
            avoidance_zone_state & pure_forward_selected
        ).float()

        # Directional avoidance reward.
        # Base-frame convention assumed here:
        #   rel_obstacle_b[:, 1] > 0 => obstacle on robot-left, avoid right (-y).
        #   rel_obstacle_b[:, 1] < 0 => obstacle on robot-right, avoid left (+y).
        obs_left_b = rel_obstacle_b[:, 1] > float(self.cfg.reward_directional_min_obstacle_y)
        obs_right_b = rel_obstacle_b[:, 1] < -float(self.cfg.reward_directional_min_obstacle_y)

        directional_avoid_state = (
            avoidance_zone_state
            & (obs_left_b | obs_right_b)
            & (~near_road_edge)
        )

        directional_avoid_reward = (
            directional_avoid_state
            & (
                (obs_left_b & avoid_right_selected)
                | (obs_right_b & avoid_left_selected)
            )
        ).float()

        directional_wrong_side_penalty = (
            directional_avoid_state
            & (
                (obs_left_b & avoid_left_selected)
                | (obs_right_b & avoid_right_selected)
            )
        ).float()

        sdf_safety_penalty = (
            obstacle_considered.float()
            * torch.clamp(
                (float(self.cfg.obstacle_safety_radius) - obstacle_clearance)
                / max(float(self.cfg.obstacle_safety_radius), 1.0e-6),
                min=0.0,
                max=1.0,
            )
        )

        # Post-avoidance recenter:
        # Once the obstacle is behind the robot along robot-goal direction, reward
        # heading recovery and penalize persistent lateral offset.
        recenter_state = (
            obstacle_considered
            & self.obstacle_active
            & (~near_goal_for_stop)
            & (obstacle_along_goal < -float(self.cfg.reward_recenter_after_x_margin))
        )

        recenter_centerline_penalty = recenter_state.float() * torch.square(local_y)
        recenter_heading_reward = recenter_state.float() * torch.clamp(heading_alignment, min=0.0, max=1.0)

        # Recenter action shaping.
        # local_y > 0 means robot is left of centerline / goal-line, so reward -y actions.
        # local_y < 0 means robot is right of centerline / goal-line, so reward +y actions.
        robot_left_of_line = local_y > float(self.cfg.reward_recenter_min_lateral_error)
        robot_right_of_line = local_y < -float(self.cfg.reward_recenter_min_lateral_error)

        recenter_action_state = recenter_state & (robot_left_of_line | robot_right_of_line)

        recenter_action_reward = (
            recenter_action_state
            & (
                (robot_left_of_line & avoid_right_selected)
                | (robot_right_of_line & avoid_left_selected)
            )
        ).float()

        recenter_wrong_action_penalty = (
            recenter_action_state
            & (
                (robot_left_of_line & avoid_left_selected)
                | (robot_right_of_line & avoid_right_selected)
            )
        ).float()

        # Direction-component aliases for recovery/progress shaping.
        # direction ids:
        # 0 forward, 1 backward, 2 +y, 3 -y,
        # 4 forward +y, 5 backward +y, 6 forward -y, 7 backward -y, 8 stop.
        x_positive_selected = (
            (self.selected_direction_ids == 0)
            | (self.selected_direction_ids == 4)
            | (self.selected_direction_ids == 6)
        )
        backward_selected = (
            (self.selected_direction_ids == 1)
            | (self.selected_direction_ids == 5)
            | (self.selected_direction_ids == 7)
        )
        lateral_only_selected = (
            (self.selected_direction_ids == 2)
            | (self.selected_direction_ids == 3)
        )

        # Static blocked forward progress:
        # When a static obstacle blocks the robot-goal corridor but clearance is
        # still safe, reward x-positive actions, including diagonal forward-left
        # and forward-right. This keeps the robot moving instead of freezing.
        static_scenario = (
            (self.scenario_ids == SCENARIO_STATIC_CENTER)
            | (self.scenario_ids == SCENARIO_STATIC_OFFSET)
        )
        static_blocked_forward_state = (
            static_scenario
            & goal_drive_blocked_by_obstacle
            & (~near_goal_for_stop)
            & (~near_road_edge)
            & (~dynamic_wait_state)
            & (~dynamic_escape_state)
            & (~obstacle_in_safety_zone)
            & (obstacle_clearance > float(self.cfg.reward_static_blocked_min_clearance))
        )

        static_blocked_forward_reward = (
            static_blocked_forward_state & x_positive_selected
        ).float()
        static_blocked_stop_penalty = (
            static_blocked_forward_state & stop_selected
        ).float()
        static_blocked_backward_penalty = (
            static_blocked_forward_state & backward_selected
        ).float()
        static_blocked_lateral_only_penalty = (
            static_blocked_forward_state & lateral_only_selected
        ).float()

        # Post-obstacle recovery:
        # After the obstacle is behind the robot, encourage forward progress and
        # penalize stop/backward/lateral-only behavior. Road-edge recovery still
        # has priority near the boundary.
        post_obstacle_recovery_state = (
            recenter_state
            & (~near_goal_for_stop)
            & (~near_road_edge)
            & (~dynamic_wait_state)
            & (~dynamic_escape_state)
        )

        post_obstacle_forward_reward = (
            post_obstacle_recovery_state & x_positive_selected
        ).float()
        post_obstacle_stop_penalty = (
            post_obstacle_recovery_state & stop_selected
        ).float()
        post_obstacle_backward_penalty = (
            post_obstacle_recovery_state & backward_selected
        ).float()
        post_obstacle_lateral_only_penalty = (
            post_obstacle_recovery_state & lateral_only_selected
        ).float()

        goal_vec_xy = self.goal_pos_w[:, :2] - root_pos[:, :2]
        goal_dir_xy = goal_vec_xy / torch.norm(goal_vec_xy, dim=-1, keepdim=True).clamp_min(1.0e-6)
        base_vel_xy = self.robot.data.root_lin_vel_w[:, :2]
        goal_velocity = torch.sum(base_vel_xy * goal_dir_xy, dim=-1)
        goal_velocity_reward = torch.clamp(
            goal_velocity / max(float(self.cfg.reward_goal_velocity_max), 1.0e-6),
            min=0.0,
            max=1.0,
        ) * (~near_goal_for_stop).float() * goal_drive_allowed.float()

        post_obstacle_goal_velocity_reward = (
            post_obstacle_recovery_state.float()
            * torch.clamp(
                goal_velocity / max(float(self.cfg.reward_goal_velocity_max), 1.0e-6),
                min=0.0,
                max=1.0,
            )
        )

        abs_wz = torch.abs(self.robot.data.root_ang_vel_w[:, 2])
        low_goal_progress = goal_dist_delta < float(self.cfg.reward_turn_without_progress_delta_threshold)

        turn_without_progress_penalty = (
            (abs_wz > float(self.cfg.reward_turn_without_progress_wz_threshold))
            & low_goal_progress
            & (~near_goal_for_stop)
        ).float() * torch.clamp(abs_wz, max=1.5) / 1.5

        circling_penalty = (
            (abs_wz > float(self.cfg.reward_circling_wz_threshold))
            & (speed_xy < float(self.cfg.reward_circling_speed_threshold))
            & (~near_goal_for_stop)
        ).float() * torch.clamp(abs_wz, max=1.5) / 1.5

        reward = (
            float(self.cfg.reward_progress_weight) * progress
            + float(self.cfg.reward_goal_distance_delta_weight) * goal_dist_delta
            - float(self.cfg.reward_goal_distance_weight) * (goal_dist / float(self.cfg.goal_x))
            + float(self.cfg.reward_heading_alignment_weight) * heading_alignment * goal_drive_allowed.float()
            - float(self.cfg.reward_heading_error_weight) * heading_error_penalty * goal_drive_allowed.float()
            - float(self.cfg.reward_time_penalty)
            - float(self.cfg.reward_stop_penalty) * stop_selected.float()
            - float(self.cfg.reward_dynamic_stop_weight) * dynamic_stop_penalty
            - float(self.cfg.reward_clear_stop_penalty) * clear_stop_penalty
            - float(self.cfg.reward_clear_backward_penalty) * clear_backward_penalty
            + float(self.cfg.reward_dynamic_wait_stop_weight) * dynamic_wait_stop_reward
            - float(self.cfg.reward_dynamic_wait_backward_penalty) * dynamic_wait_backward_penalty
            + float(self.cfg.reward_dynamic_escape_backward_weight) * dynamic_escape_backward_reward
            - float(self.cfg.reward_dynamic_escape_stop_penalty) * dynamic_escape_stop_penalty
            - float(self.cfg.reward_dynamic_forward_into_hazard_penalty) * dynamic_forward_into_hazard_penalty
            + float(self.cfg.reward_straight_clear_forward_weight) * straight_clear_forward_reward
            - float(self.cfg.reward_straight_clear_lateral_penalty) * straight_clear_lateral_penalty
            - float(self.cfg.reward_straight_clear_yaw_penalty) * straight_clear_yaw_penalty
            - float(self.cfg.reward_straight_clear_centerline_weight) * straight_clear_centerline_penalty
            + float(self.cfg.reward_avoidance_zone_lateral_weight) * avoidance_zone_lateral_reward
            + float(self.cfg.reward_avoidance_zone_progress_weight) * avoidance_zone_progress_reward
            - float(self.cfg.reward_avoidance_zone_forward_blocked_penalty) * avoidance_zone_forward_blocked_penalty
            + float(self.cfg.reward_directional_avoid_weight) * directional_avoid_reward
            - float(self.cfg.reward_directional_wrong_side_penalty) * directional_wrong_side_penalty
            - float(self.cfg.reward_sdf_safety_weight) * sdf_safety_penalty
            - float(self.cfg.reward_recenter_after_obstacle_weight) * recenter_centerline_penalty
            + float(self.cfg.reward_recenter_heading_weight) * recenter_heading_reward
            + float(self.cfg.reward_recenter_action_weight) * recenter_action_reward
            - float(self.cfg.reward_recenter_wrong_action_penalty) * recenter_wrong_action_penalty
            - float(self.cfg.reward_road_edge_soft_weight) * road_edge_soft_penalty
            + float(self.cfg.reward_road_edge_action_weight) * road_edge_recover_action_reward
            - float(self.cfg.reward_road_edge_wrong_action_penalty) * road_edge_wrong_action_penalty_term
            + float(self.cfg.reward_static_blocked_forward_weight) * static_blocked_forward_reward
            - float(self.cfg.reward_static_blocked_stop_penalty) * static_blocked_stop_penalty
            - float(self.cfg.reward_static_blocked_backward_penalty) * static_blocked_backward_penalty
            - float(self.cfg.reward_static_blocked_lateral_only_penalty) * static_blocked_lateral_only_penalty
            + float(self.cfg.reward_post_obstacle_forward_weight) * post_obstacle_forward_reward
            + float(self.cfg.reward_post_obstacle_goal_velocity_weight) * post_obstacle_goal_velocity_reward
            - float(self.cfg.reward_post_obstacle_stop_penalty) * post_obstacle_stop_penalty
            - float(self.cfg.reward_post_obstacle_backward_penalty) * post_obstacle_backward_penalty
            - float(self.cfg.reward_post_obstacle_lateral_only_penalty) * post_obstacle_lateral_only_penalty
            - float(self.cfg.reward_idle_weight) * idle_penalty
            - float(self.cfg.reward_no_progress_weight) * no_progress_penalty
            - float(self.cfg.reward_lateral_weight) * lateral_penalty
            - float(self.cfg.reward_proximity_weight) * proximity_penalty
            - float(self.cfg.reward_too_close_weight) * too_close.float()
            - float(self.cfg.reward_blocked_idle_weight) * blocked_idle_penalty
            - float(self.cfg.reward_ttc_weight) * ttc_penalty
            - float(self.cfg.reward_turn_without_progress_weight) * turn_without_progress_penalty
            - float(self.cfg.reward_circling_weight) * circling_penalty
            - float(self.cfg.reward_collision_weight) * collision.float()
            - float(self.cfg.reward_out_of_road_weight) * out_of_road.float()
            - float(self.cfg.reward_fall_weight) * fall_down.float()
            + float(self.cfg.reward_goal_slow_weight) * goal_slow_reward
            + float(self.cfg.reward_goal_hold_weight) * goal_hold_reward
            + float(self.cfg.reward_goal_velocity_weight) * goal_velocity_reward
            + float(self.cfg.reward_reached_goal_weight) * reached_goal.float()
            + float(self.cfg.reward_goal_stop_weight) * goal_stop_bonus
        )

        update_hisaf_metrics(self, reward)
        return reward


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        root_pos = self.robot.data.root_pos_w

        dist_to_obstacle = torch.norm((self.obstacle_pos_w - root_pos)[:, :2], dim=-1)
        is_baseline = self.scenario_ids == SCENARIO_BASELINE
        obstacle_considered = (~is_baseline) & self.obstacle_active
        collision_distance = self.obstacle_radius_buf + float(self.cfg.robot_safe_radius) * 0.5

        collision = obstacle_considered & (dist_to_obstacle < collision_distance)
        if bool(getattr(self, "multi_dynamic_enabled", False)):
            collision = collision | self._compute_multi_dynamic_collision(root_pos)

        local_y = root_pos[:, 1] - self.scene.env_origins[:, 1]
        hard_road_half_width = self.cfg.road_width * 0.5
        raw_out_of_road = torch.abs(local_y) > hard_road_half_width
        road_offset_abs_m = torch.abs(local_y)
        road_offset_den = max(float(hard_road_half_width), 1.0e-6)
        road_offset_ratio = road_offset_abs_m / road_offset_den

        hard_road_tolerance = torch.full_like(
            local_y,
            max(0.0, float(getattr(self.cfg, "hard_road_tolerance_m", 0.0))),
        )
        if bool(getattr(self, "multi_dynamic_enabled", False)) and hasattr(self, "_multi_dynamic_scenario_mask"):
            multi_hard_tol = max(
                0.0,
                float(getattr(self.cfg, "multi_dynamic_hard_road_tolerance_m", 0.0)),
            )
            multi_mask = self._multi_dynamic_scenario_mask()
            hard_road_tolerance = torch.where(
                multi_mask,
                torch.maximum(hard_road_tolerance, torch.full_like(local_y, multi_hard_tol)),
                hard_road_tolerance,
            )

        termination_out_of_road = torch.abs(local_y) > (hard_road_half_width + hard_road_tolerance)

        if (
            bool(getattr(self.cfg, "multi_dynamic_ignore_out_of_road_termination", False))
            and bool(getattr(self, "multi_dynamic_enabled", False))
            and hasattr(self, "_multi_dynamic_scenario_mask")
        ):
            multi_mask = self._multi_dynamic_scenario_mask()
            termination_out_of_road = torch.where(
                multi_mask,
                torch.zeros_like(termination_out_of_road, dtype=torch.bool),
                termination_out_of_road,
            )

        goal_dist = torch.norm(self.goal_pos_w[:, :2] - root_pos[:, :2], dim=-1)
        reached_goal = goal_dist < float(self.cfg.reached_goal_radius)
        fall_down = root_pos[:, 2] < self.cfg.fall_height_threshold
        in_grace = self.episode_length_buf < int(self.cfg.termination_grace_steps)

        terminated = reached_goal | ((collision | termination_out_of_road | fall_down) & (~in_grace))
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        success_road_tolerance = torch.full_like(
            local_y,
            max(0.0, float(getattr(self.cfg, "success_road_tolerance_m", 0.0))),
        )
        if bool(getattr(self, "multi_dynamic_enabled", False)) and hasattr(self, "_multi_dynamic_scenario_mask"):
            multi_success_tol = max(
                0.0,
                float(getattr(self.cfg, "success_multi_dynamic_road_tolerance_m", 0.0)),
            )
            multi_mask = self._multi_dynamic_scenario_mask()
            success_road_tolerance = torch.where(
                multi_mask,
                torch.maximum(success_road_tolerance, torch.full_like(local_y, multi_success_tol)),
                success_road_tolerance,
            )

        success_out_of_road = torch.abs(local_y) > (hard_road_half_width + success_road_tolerance)
        if bool(getattr(self.cfg, "success_ignore_out_of_road", False)):
            success_out_of_road = torch.zeros_like(success_out_of_road, dtype=torch.bool)

        goal_reach_success = reached_goal & (~collision) & (~fall_down)

        self._last_collision = collision
        self._last_out_of_road = raw_out_of_road
        self._last_raw_out_of_road = raw_out_of_road
        self._last_termination_out_of_road = termination_out_of_road
        self._last_success_out_of_road = success_out_of_road
        self._last_goal_reach_success = goal_reach_success
        self._last_road_offset_abs_m = road_offset_abs_m
        self._last_road_offset_ratio = road_offset_ratio
        self._last_hard_road_tolerance_m = hard_road_tolerance
        self._last_success_road_tolerance_m = success_road_tolerance
        self._last_reached_goal = reached_goal
        self._last_fall_down = fall_down
        self._last_time_out = time_out

        # Iteration-level success/failure counters.
        done_any_for_metrics = terminated | time_out
        success = reached_goal & (~collision) & (~success_out_of_road) & (~fall_down)
        if hasattr(self, "hisaf_done_count"):
            done_float_for_metrics = done_any_for_metrics.float()
            self.hisaf_done_count += float(done_float_for_metrics.sum().detach().cpu().item())
            self.hisaf_success_count += float((success.float() * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_collision_count += float((collision.float() * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_out_of_road_count += float((raw_out_of_road.float() * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_fall_count += float((fall_down.float() * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_timeout_count += float((time_out.float() * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_goal_dist_done_sum += float((goal_dist * done_float_for_metrics).sum().detach().cpu().item())
            self.hisaf_episode_length_done_sum += float(
                (self.episode_length_buf.float() * done_float_for_metrics).sum().detach().cpu().item()
            )

        # Episode-level metrics for TensorBoard / checkpoint selection.
        # Keep this block side-effect-only: it must not change termination logic.
        done_any = terminated | time_out
        done_float = done_any.float()
        denom = torch.clamp(done_float.sum(), min=1.0)

        if not hasattr(self, "extras") or self.extras is None:
            self.extras = {}
        log = self.extras.setdefault("log", {})

        log["episode/reached_goal_rate"] = (reached_goal.float() * done_float).sum() / denom
        log["episode/collision_rate"] = (collision.float() * done_float).sum() / denom
        log["episode/out_of_road_rate"] = (raw_out_of_road.float() * done_float).sum() / denom
        log["episode/termination_out_of_road_rate"] = (termination_out_of_road.float() * done_float).sum() / denom
        log["episode/success_out_of_road_rate"] = (success_out_of_road.float() * done_float).sum() / denom
        log["episode/success_rate"] = (success.float() * done_float).sum() / denom
        log["episode/goal_reach_success_rate"] = (goal_reach_success.float() * done_float).sum() / denom
        log["episode/road_offset_ratio_on_done"] = (road_offset_ratio * done_float).sum() / denom
        log["episode/road_offset_gt_5pct_rate"] = ((road_offset_ratio >= 0.05).float() * done_float).sum() / denom
        log["episode/road_offset_gt_10pct_rate"] = ((road_offset_ratio >= 0.10).float() * done_float).sum() / denom
        log["episode/road_offset_gt_15pct_rate"] = ((road_offset_ratio >= 0.15).float() * done_float).sum() / denom
        log["episode/fall_rate"] = (fall_down.float() * done_float).sum() / denom
        log["episode/timeout_rate"] = (time_out.float() * done_float).sum() / denom
        log["episode/mean_goal_dist_on_done"] = (goal_dist * done_float).sum() / denom

        return terminated, time_out


    def _sample_balanced_scenario_ids(self, num_reset: int) -> torch.Tensor:
        """Assign scenarios with near-balanced counts inside a reset batch.

        If k scenarios are enabled and n environments are reset, each enabled
        scenario appears either floor(n / k) or ceil(n / k) times, then the
        assignment is shuffled. This avoids long-run random imbalance across
        functional scenarios.
        """
        n = int(num_reset)
        if n <= 0:
            return torch.empty(0, dtype=torch.long, device=self.device)

        if int(self.cfg.force_scenario) >= 0:
            return torch.full((n,), int(self.cfg.force_scenario), dtype=torch.long, device=self.device)

        enabled_scenarios_env = os.environ.get("HISAF_ENABLED_SCENARIOS", "").strip()
        if enabled_scenarios_env:
            enabled_values = [
                int(x.strip())
                for x in enabled_scenarios_env.split(",")
                if x.strip() != ""
            ]
            if len(enabled_values) <= 0:
                raise RuntimeError("HISAF_ENABLED_SCENARIOS is set but empty")
        else:
            enabled_values = list(self.cfg.enabled_scenarios)

        if len(enabled_values) <= 0:
            raise RuntimeError("enabled_scenarios must contain at least one scenario id")

        enabled = torch.tensor(enabled_values, dtype=torch.long, device=self.device)
        repeats = (n + int(enabled.numel()) - 1) // int(enabled.numel())
        scenario_ids = enabled.repeat(repeats)[:n]
        perm = torch.randperm(n, device=self.device)
        return scenario_ids[perm]

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)

        num_reset = len(env_ids)

        root_state = self.robot.data.default_root_state[env_ids].clone()
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        root_state[:, 0] = 0.0
        root_state[:, 1] = 0.0

        if bool(self.cfg.locomotion_reset_randomize):
            root_state[:, 0] += torch.empty(num_reset, device=self.device).uniform_(
                -float(self.cfg.reset_base_xy_range), float(self.cfg.reset_base_xy_range)
            )
            root_state[:, 1] += torch.empty(num_reset, device=self.device).uniform_(
                -float(self.cfg.reset_base_xy_range), float(self.cfg.reset_base_xy_range)
            )

            yaw = torch.empty(num_reset, device=self.device).uniform_(
                -float(self.cfg.reset_base_yaw_range), float(self.cfg.reset_base_yaw_range)
            )
            root_state[:, 3:7] = self._yaw_to_quat_wxyz(yaw)

            root_state[:, 7:10] = torch.empty((num_reset, 3), device=self.device).uniform_(
                -float(self.cfg.reset_base_lin_vel_range), float(self.cfg.reset_base_lin_vel_range)
            )
            root_state[:, 10:13] = torch.empty((num_reset, 3), device=self.device).uniform_(
                -float(self.cfg.reset_base_ang_vel_range), float(self.cfg.reset_base_ang_vel_range)
            )

            joint_noise = torch.empty(joint_pos.shape, device=self.device).uniform_(
                -float(self.cfg.reset_joint_pos_noise), float(self.cfg.reset_joint_pos_noise)
            )
            joint_pos = joint_pos + joint_noise
            joint_vel[:] = 0.0

        if bool(getattr(self.cfg, "reset_randomize_yaw", False)):
            yaw = torch.empty(num_reset, device=self.device).uniform_(
                -float(self.cfg.reset_base_yaw_range), float(self.cfg.reset_base_yaw_range)
            )
            root_state[:, 3:7] = self._yaw_to_quat_wxyz(yaw)

        root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        scenario_ids = self._sample_balanced_scenario_ids(num_reset)

        self.scenario_ids[env_ids] = scenario_ids

        self.goal_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.goal_pos_w[env_ids, 0] += self.cfg.goal_x

        self._set_obstacle_far_away(env_ids)
        self.obstacle_active[env_ids] = False
        self.obstacle_spawn_timer[env_ids] = 0.0
        self.obstacle_radius_buf[env_ids] = self._sample_obstacle_radius(len(env_ids))

        center_ids = env_ids[scenario_ids == SCENARIO_STATIC_CENTER]
        if len(center_ids) > 0:
            self._reset_static_center_obstacles(center_ids)

        offset_ids = env_ids[scenario_ids == SCENARIO_STATIC_OFFSET]
        if len(offset_ids) > 0:
            self._reset_static_offset_obstacles(offset_ids)

        danger_start_ids = env_ids[scenario_ids == SCENARIO_STATIC_DANGER_START]
        if len(danger_start_ids) > 0:
            self._reset_static_danger_start_obstacles(danger_start_ids)

        # Scenario 7 intentionally leaves the obstacle inactive/far away.
        clear_strict_ids = env_ids[scenario_ids == SCENARIO_CLEAR_STRAIGHT_STRICT]
        if len(clear_strict_ids) > 0:
            self._set_obstacle_far_away(clear_strict_ids)

        dyn_ids = env_ids[
            (scenario_ids == SCENARIO_DYNAMIC_CROSSING)
            | (scenario_ids == SCENARIO_DYNAMIC_LEFT)
            | (scenario_ids == SCENARIO_DYNAMIC_RIGHT)
            | (scenario_ids == SCENARIO_DYNAMIC_ALGO_RISK)
        ]
        if len(dyn_ids) > 0:
            self._reset_dynamic_obstacles(dyn_ids, initial=True)

        multi_dyn_ids = env_ids[
            (scenario_ids == SCENARIO_MULTI_DYNAMIC_CROSSING_2)
            | (scenario_ids == SCENARIO_MULTI_DYNAMIC_CROSSING_3)
        ]
        if len(multi_dyn_ids) > 0:
            self._reset_multi_dynamic_obstacles(multi_dyn_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.locomotion_command_w[env_ids] = 0.0
        self.locomotion_desired_command_w[env_ids] = 0.0
        self.locomotion_command_publish_timer[env_ids] = 0.0
        self.locomotion_last_published_direction_ids[env_ids] = -1
        self.locomotion_last_published_yaw_ids[env_ids] = -1
        self.locomotion_command_update_mask[env_ids] = False
        self.locomotion_action_bridge.reset(env_ids)
        self.locomotion_last_action[env_ids] = 0.0
        self.locomotion_joint_pos_target[env_ids] = self.robot.data.default_joint_pos[env_ids]

        self.selected_vx_ids[env_ids] = 2
        self.selected_vy_ids[env_ids] = 1
        self.selected_wz_ids[env_ids] = 1

        self.selected_direction_ids[env_ids] = 0
        self.selected_yaw_ids[env_ids] = 1
        self.prev_selected_direction_ids[env_ids] = 0
        self.prev_selected_yaw_ids[env_ids] = 1
        self.raw_direction_switch_penalty[env_ids] = 0.0
        self.raw_yaw_switch_penalty[env_ids] = 0.0
        self.command_delta_penalty[env_ids] = 0.0
        self.prev_locomotion_target_cmd[env_ids] = 0.0

        self.selected_direction_onehot[env_ids] = 0.0
        self.selected_direction_onehot[env_ids, 0] = 1.0

        self.selected_yaw_onehot[env_ids] = 0.0
        self.selected_yaw_onehot[env_ids, 1] = 1.0

        self.radar_bev_obs[env_ids] = 0.0
        if hasattr(self, "radar_bev_velocity_obs"):
            self.radar_bev_velocity_obs[env_ids] = 0.0
        self.waypoint_pos_b[env_ids] = 0.0
        self.waypoint_features[env_ids] = 0.0

        self.command_dir_w[env_ids] = 0.0
        self.command_speed[env_ids] = 0.0
        self.last_robot_pos_w[env_ids] = root_state[:, :3]
        self.progress_buf[env_ids] = 0.0
        self.goal_hold_steps[env_ids] = 0
        self.goal_holding_buf[env_ids] = False
        self._reset_radar_bev_history(env_ids)

        self.prev_goal_dist[env_ids] = torch.norm(
            (self.goal_pos_w[env_ids, :2] - root_state[:, :2]), dim=-1
        )

        self._apply_debug_force_obstacle_local_xy(env_ids)

        self._sync_obstacle_to_sim(env_ids)

    def _mirror_signs(self, n: int, *, first_positive: bool = True) -> torch.Tensor:
        """Return signs [+1, -1, +1, -1, ...] or the opposite.

        Used to create left/right mirrored obstacle pairs inside each scenario subset.
        """
        signs = torch.ones(n, device=self.device)
        signs[1::2] = -1.0
        if not first_positive:
            signs = -signs
        return signs

    def _sample_pair_uniform(self, n: int, low: float, high: float) -> torch.Tensor:
        """Sample one value per pair and repeat it for mirrored env pairs."""
        if n <= 0:
            return torch.empty(0, device=self.device)
        pair_n = (n + 1) // 2
        vals = float(low) + torch.rand(pair_n, device=self.device) * (float(high) - float(low))
        return vals.repeat_interleave(2)[:n]

    def _sample_fixed_mid_x(self, n: int, *, paired: bool = True) -> torch.Tensor:
        """Sample obstacle x around a fixed route-midpoint.

        paired=True repeats the same x value for mirrored env pairs.
        With obstacle_x_jitter=0.0 this returns constant obstacle_mid_x.
        """
        if n <= 0:
            return torch.empty(0, device=self.device)
        mid = float(self.cfg.obstacle_mid_x)
        jitter = max(float(self.cfg.obstacle_x_jitter), 0.0)
        if jitter <= 0.0:
            return torch.full((n,), mid, device=self.device)

        low = mid - jitter
        high = mid + jitter
        if paired:
            return self._sample_pair_uniform(n, low, high)
        return low + torch.rand(n, device=self.device) * (high - low)

    def _sample_pair_radius(self, n: int) -> torch.Tensor:
        return self._sample_pair_uniform(n, float(self.cfg.obstacle_radius_min), float(self.cfg.obstacle_radius_max))

    def _sample_pair_spawn_delay(self, n: int) -> torch.Tensor:
        return self._sample_pair_uniform(
            n,
            float(self.cfg.dynamic_obstacle_spawn_delay_min_s),
            float(self.cfg.dynamic_obstacle_spawn_delay_max_s),
        )

    def _sample_obstacle_radius(self, n: int) -> torch.Tensor:
        r_min = float(self.cfg.obstacle_radius_min)
        r_max = float(self.cfg.obstacle_radius_max)
        return r_min + torch.rand(n, device=self.device) * (r_max - r_min)

    def _set_obstacle_far_away(self, env_ids: torch.Tensor):
        self.obstacle_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.obstacle_pos_w[env_ids, 0] += 100.0
        self.obstacle_pos_w[env_ids, 1] += 100.0
        self.obstacle_pos_w[env_ids, 2] += 0.35
        self.obstacle_vel_w[env_ids] = 0.0
        self.obstacle_active[env_ids] = False
        if hasattr(self, "multi_obstacle_pos_w"):
            self._set_multi_obstacles_far_away(env_ids)

    def _apply_debug_force_obstacle_local_xy(self, env_ids: torch.Tensor):
        """Optional debug override for obstacle local x/y.

        Env vars:
          HISAF_FORCE_OBSTACLE_LOCAL_X=4.6
          HISAF_FORCE_OBSTACLE_LOCAL_Y=0.8 or -0.8

        This is intended for play/debug only. It only affects active obstacles.
        """
        x_env = os.environ.get("HISAF_FORCE_OBSTACLE_LOCAL_X", "").strip()
        y_env = os.environ.get("HISAF_FORCE_OBSTACLE_LOCAL_Y", "").strip()
        if not x_env and not y_env:
            return

        active_ids = env_ids[self.obstacle_active[env_ids]]
        if len(active_ids) <= 0:
            return

        if x_env:
            self.obstacle_pos_w[active_ids, 0] = self.scene.env_origins[active_ids, 0] + float(x_env)
        if y_env:
            self.obstacle_pos_w[active_ids, 1] = self.scene.env_origins[active_ids, 1] + float(y_env)

    def _sample_spawn_clearance(self, n: int) -> torch.Tensor:
        base = float(self.cfg.obstacle_spawn_clearance_base)
        rand = float(self.cfg.obstacle_spawn_clearance_rand)
        return base + torch.rand(n, device=self.device) * rand

    def _sample_safe_obstacle_local_xy(
        self,
        env_ids: torch.Tensor,
        x_min: float,
        x_max: float,
        y_min: torch.Tensor | float,
        y_max: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample local obstacle xy while avoiding immediate robot overlap.

        This reads GO2's current root position:
            self.robot.data.root_pos_w[env_ids, :2]

        It avoids spawning the obstacle center closer than:
            robot_safe_radius + obstacle_radius + 0.2m + random margin
        """
        n = len(env_ids)
        if n == 0:
            return torch.empty(0, device=self.device), torch.empty(0, device=self.device)

        if not torch.is_tensor(y_min):
            y_min_t = torch.full((n,), float(y_min), device=self.device)
        else:
            y_min_t = y_min.to(device=self.device).float()
        if not torch.is_tensor(y_max):
            y_max_t = torch.full((n,), float(y_max), device=self.device)
        else:
            y_max_t = y_max.to(device=self.device).float()

        robot_local_xy = self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2]
        radius = self.obstacle_radius_buf[env_ids]
        safe_dist = float(self.cfg.robot_safe_radius) + radius + self._sample_spawn_clearance(n)

        x = torch.empty(n, device=self.device)
        y = torch.empty(n, device=self.device)
        valid = torch.zeros(n, dtype=torch.bool, device=self.device)

        max_attempts = int(self.cfg.obstacle_spawn_max_attempts)
        for _ in range(max_attempts):
            need = ~valid
            if not torch.any(need):
                break
            m = int(need.sum().item())

            x_new = float(x_min) + torch.rand(m, device=self.device) * (float(x_max) - float(x_min))
            y_lo = y_min_t[need]
            y_hi = y_max_t[need]
            y_new = y_lo + torch.rand(m, device=self.device) * (y_hi - y_lo)

            cand = torch.stack([x_new, y_new], dim=-1)
            dist = torch.norm(cand - robot_local_xy[need], dim=-1)

            goal_local_xy = torch.zeros_like(cand)
            goal_local_xy[:, 0] = float(self.cfg.goal_x)
            goal_clearance = float(self.cfg.obstacle_goal_clearance_radius)
            dist_to_goal = torch.norm(cand - goal_local_xy, dim=-1)

            ok = (dist > safe_dist[need]) & (dist_to_goal > goal_clearance)

            idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
            if torch.any(ok):
                good = idx[ok]
                x[good] = x_new[ok]
                y[good] = y_new[ok]
                valid[good] = True

        if torch.any(~valid):
            # Conservative fallback: place obstacle safely ahead of the robot.
            idx = torch.nonzero(~valid, as_tuple=False).squeeze(-1)
            x[idx] = torch.clamp(
                robot_local_xy[idx, 0] + safe_dist[idx] + 0.5,
                min=float(x_min),
                max=float(x_max),
            )
            y[idx] = torch.clamp(robot_local_xy[idx, 1], min=y_min_t[idx], max=y_max_t[idx])

        return x, y


    def _reset_static_danger_start_obstacles(self, env_ids: torch.Tensor):
        """Place a static obstacle close in front of the robot for escape-first training.

        The obstacle is intentionally close enough to require backing out before
        bypassing, but not forced into the hard-collision region at reset.
        """
        n = len(env_ids)
        if n == 0:
            return

        self.obstacle_radius_buf[env_ids] = self._sample_pair_radius(n)

        x_min = float(self.cfg.static_danger_start_obstacle_x_min)
        x_max = float(self.cfg.static_danger_start_obstacle_x_max)
        y_abs = float(self.cfg.static_danger_start_obstacle_y_abs)

        x = x_min + torch.rand(n, device=self.device) * (x_max - x_min)
        y = torch.empty(n, device=self.device).uniform_(-y_abs, y_abs)

        self.obstacle_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.obstacle_pos_w[env_ids, 0] += x
        self.obstacle_pos_w[env_ids, 1] += y
        self.obstacle_pos_w[env_ids, 2] += 0.35
        self.obstacle_vel_w[env_ids] = 0.0
        self.obstacle_active[env_ids] = True

    def _reset_static_center_obstacles(self, env_ids: torch.Tensor):
        n = len(env_ids)
        if bool(self.cfg.static_obstacle_mirror_pairs):
            self.obstacle_radius_buf[env_ids] = self._sample_pair_radius(n)

            x_min = float(self.cfg.static_obstacle_x_min)
            x_max = max(x_min + 0.1, float(self.cfg.goal_x) - float(self.cfg.static_obstacle_x_max_margin))
            y_abs = float(self.cfg.static_center_y_abs)

            x = self._sample_fixed_mid_x(n, paired=True)
            y_mag = self._sample_pair_uniform(n, 0.0, y_abs)
            y = self._mirror_signs(n) * y_mag
        else:
            self.obstacle_radius_buf[env_ids] = self._sample_obstacle_radius(n)

            x_min = float(self.cfg.static_obstacle_x_min)
            x_max = max(x_min + 0.1, float(self.cfg.goal_x) - float(self.cfg.static_obstacle_x_max_margin))
            y_abs = float(self.cfg.static_center_y_abs)
            _, y = self._sample_safe_obstacle_local_xy(env_ids, x_min, x_max, -y_abs, y_abs)
            x = self._sample_fixed_mid_x(n, paired=False)

        self.obstacle_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.obstacle_pos_w[env_ids, 0] += x
        self.obstacle_pos_w[env_ids, 1] += y
        self.obstacle_pos_w[env_ids, 2] += 0.35
        self.obstacle_vel_w[env_ids] = 0.0
        self.obstacle_active[env_ids] = True

    def _reset_static_offset_obstacles(self, env_ids: torch.Tensor):
        n = len(env_ids)

        x_min = float(self.cfg.static_obstacle_x_min)
        x_max = max(x_min + 0.1, float(self.cfg.goal_x) - float(self.cfg.static_obstacle_x_max_margin))
        y_min_abs = float(self.cfg.static_offset_y_min)
        y_max_abs = float(self.cfg.road_width) * float(self.cfg.static_offset_y_max_ratio)

        if bool(self.cfg.static_obstacle_mirror_pairs):
            self.obstacle_radius_buf[env_ids] = self._sample_pair_radius(n)
            x = self._sample_fixed_mid_x(n, paired=True)
            y_mag = self._sample_pair_uniform(n, y_min_abs, y_max_abs)
            y = self._mirror_signs(n) * y_mag
        else:
            self.obstacle_radius_buf[env_ids] = self._sample_obstacle_radius(n)
            side = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
            mag_min = torch.full((n,), y_min_abs, device=self.device)
            mag_max = torch.full((n,), y_max_abs, device=self.device)
            lo = torch.where(side > 0, mag_min, -mag_max)
            hi = torch.where(side > 0, mag_max, -mag_min)
            _, y = self._sample_safe_obstacle_local_xy(env_ids, x_min, x_max, lo, hi)
            x = self._sample_fixed_mid_x(n, paired=False)

        self.obstacle_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.obstacle_pos_w[env_ids, 0] += x
        self.obstacle_pos_w[env_ids, 1] += y
        self.obstacle_pos_w[env_ids, 2] += 0.35
        self.obstacle_vel_w[env_ids] = 0.0
        self.obstacle_active[env_ids] = True

    def _sample_dynamic_spawn_delay(self, n: int) -> torch.Tensor:
        d_min = float(self.cfg.dynamic_obstacle_spawn_delay_min_s)
        d_max = float(self.cfg.dynamic_obstacle_spawn_delay_max_s)
        return d_min + torch.rand(n, device=self.device) * (d_max - d_min)

    def _reset_dynamic_obstacles(self, env_ids: torch.Tensor, initial: bool = False):
        n = len(env_ids)
        if bool(self.cfg.dynamic_obstacle_mirror_pairs):
            self.obstacle_radius_buf[env_ids] = self._sample_pair_radius(n)
            self.obstacle_spawn_timer[env_ids] = self._sample_pair_spawn_delay(n)
        else:
            self.obstacle_radius_buf[env_ids] = self._sample_obstacle_radius(n)
            self.obstacle_spawn_timer[env_ids] = self._sample_dynamic_spawn_delay(n)

        self._set_obstacle_far_away(env_ids)

        # IsaacLab DirectRLEnv reset hooks are task-defined, so the obstacle timing
        # is handled explicitly here. When spawn delay is configured as zero, dynamic
        # obstacles should be visible from the beginning of the episode instead of
        # waiting for the first timer-based update after reset.
        ready_mask = self.obstacle_spawn_timer[env_ids] <= 0.0
        if not initial:
            ready_mask[:] = True
        ready_ids = env_ids[ready_mask]
        if len(ready_ids) > 0:
            self._respawn_dynamic_obstacles(ready_ids)

    def _respawn_dynamic_obstacles(self, env_ids: torch.Tensor):
        """Spawn one-way dynamic crossing obstacles.

        Scenario 3: mirrored left/right pairs.
        Scenario 4: force left-coming obstacle for debug.
        Scenario 5: force right-coming obstacle for debug.
        """
        n = len(env_ids)
        if n == 0:
            return

        scenario_local = self.scenario_ids[env_ids]

        x_min = float(self.cfg.dynamic_obstacle_x_min)
        x_max = max(x_min + 0.1, float(self.cfg.goal_x) - float(self.cfg.dynamic_obstacle_x_max_margin))

        if bool(self.cfg.dynamic_obstacle_mirror_pairs):
            self.obstacle_radius_buf[env_ids] = self._sample_pair_radius(n)
            x_pair = self._sample_fixed_mid_x(n, paired=True)
            speed_pair = self._sample_pair_uniform(
                n,
                float(self.cfg.dynamic_obstacle_min_speed),
                float(self.cfg.dynamic_obstacle_max_speed),
            )
            side = self._mirror_signs(n)

            # Override side for single-side debug scenarios.
            scenario_local = self.scenario_ids[env_ids]
            side = torch.where(scenario_local == SCENARIO_DYNAMIC_LEFT, torch.ones_like(side), side)
            side = torch.where(scenario_local == SCENARIO_DYNAMIC_RIGHT, -torch.ones_like(side), side)
            # Scenario 8 keeps mirrored random side, but gets extra algorithmic risk reward.
        else:
            self.obstacle_radius_buf[env_ids] = self._sample_obstacle_radius(n)
            x_pair = None
            speed_pair = None
            side = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)

        spawn_y_abs = float(self.cfg.road_width) * 0.5 + float(self.cfg.dynamic_obstacle_spawn_y_margin)
        y = side * spawn_y_abs

        # Avoid spawning a crossing obstacle directly on GO2's current x line.
        # This prevents immediate unavoidable hits while still allowing future path interaction.
        robot_local_xy = self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2]
        radius = self.obstacle_radius_buf[env_ids]
        safe_dist = float(self.cfg.robot_safe_radius) + radius + self._sample_spawn_clearance(n)

        x = torch.empty(n, device=self.device)
        valid = torch.zeros(n, dtype=torch.bool, device=self.device)

        max_attempts = int(self.cfg.obstacle_spawn_max_attempts)
        for _ in range(max_attempts):
            need = ~valid
            if not torch.any(need):
                break
            m = int(need.sum().item())

            if x_pair is not None:
                x_new = x_pair[need]
            else:
                x_new = self._sample_fixed_mid_x(m, paired=False)
            dist_at_crossing = torch.abs(x_new - robot_local_xy[need, 0])
            dist_to_goal_x = torch.abs(x_new - float(self.cfg.goal_x))
            ok = (dist_at_crossing > safe_dist[need]) & (
                dist_to_goal_x > float(self.cfg.obstacle_goal_clearance_radius)
            )

            idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
            if torch.any(ok):
                good = idx[ok]
                x[good] = x_new[ok]
                valid[good] = True

        if torch.any(~valid):
            idx = torch.nonzero(~valid, as_tuple=False).squeeze(-1)
            x[idx] = torch.clamp(
                robot_local_xy[idx, 0] + safe_dist[idx] + 0.5,
                min=x_min,
                max=x_max,
            )

        if speed_pair is not None:
            speed = speed_pair
        else:
            speed = float(self.cfg.dynamic_obstacle_min_speed) + torch.rand(n, device=self.device) * (
                float(self.cfg.dynamic_obstacle_max_speed) - float(self.cfg.dynamic_obstacle_min_speed)
            )

        # DynamicTransfer scenario-specific distribution shifts.
        fast_mask = scenario_local == SCENARIO_DYNAMIC_TRANSFER_FAST
        early_mask = scenario_local == SCENARIO_DYNAMIC_TRANSFER_EARLY
        late_mask = scenario_local == SCENARIO_DYNAMIC_TRANSFER_LATE

        if torch.any(fast_mask):
            fast_min = float(self.cfg.dynamic_transfer_fast_min_speed)
            fast_max = max(fast_min, float(self.cfg.dynamic_transfer_fast_max_speed))
            speed[fast_mask] = fast_min + torch.rand(
                int(fast_mask.sum().item()), device=self.device
            ) * (fast_max - fast_min)

        if torch.any(early_mask):
            x[early_mask] = float(self.cfg.dynamic_transfer_early_x)

        if torch.any(late_mask):
            x[late_mask] = float(self.cfg.dynamic_transfer_late_x)

        self.obstacle_pos_w[env_ids] = self.scene.env_origins[env_ids]
        self.obstacle_pos_w[env_ids, 0] += x
        self.obstacle_pos_w[env_ids, 1] += y
        self.obstacle_pos_w[env_ids, 2] += 0.35

        self.obstacle_vel_w[env_ids] = 0.0
        self.obstacle_vel_w[env_ids, 1] = -side * speed

        diag_mask = scenario_local == SCENARIO_DYNAMIC_TRANSFER_DIAGONAL
        if torch.any(diag_mask):
            diag_ratio = float(self.cfg.dynamic_transfer_diagonal_x_speed_ratio)
            self.obstacle_vel_w[env_ids[diag_mask], 0] = -side[diag_mask] * speed[diag_mask] * diag_ratio

        self.obstacle_active[env_ids] = True
        self._apply_debug_force_obstacle_local_xy(env_ids)
        self.obstacle_spawn_timer[env_ids] = 0.0

    def _update_dynamic_obstacles(self, dt: float):
        if bool(getattr(self, "multi_dynamic_enabled", False)):
            self._update_multi_dynamic_obstacles(dt)

        is_dynamic = (
            (self.scenario_ids == SCENARIO_DYNAMIC_CROSSING)
            | (self.scenario_ids == SCENARIO_DYNAMIC_LEFT)
            | (self.scenario_ids == SCENARIO_DYNAMIC_RIGHT)
            | (self.scenario_ids == SCENARIO_DYNAMIC_ALGO_RISK)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_FAST)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_EARLY)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_LATE)
            | (self.scenario_ids == SCENARIO_DYNAMIC_TRANSFER_DIAGONAL)
        )

        active_dynamic = is_dynamic & self.obstacle_active
        if torch.any(active_dynamic):
            self.obstacle_pos_w[active_dynamic] += self.obstacle_vel_w[active_dynamic] * dt

            local_y = self.obstacle_pos_w[:, 1] - self.scene.env_origins[:, 1]
            exit_y = float(self.cfg.road_width) * 0.5 + float(self.cfg.dynamic_obstacle_exit_y_margin)
            left_scene = active_dynamic & (torch.abs(local_y) > exit_y)

            if torch.any(left_scene):
                ids = torch.nonzero(left_scene, as_tuple=False).squeeze(-1)
                self._set_obstacle_far_away(ids)
                # Current stage: dynamic obstacle crosses once per episode only.
                # Do not respawn after it exits the scene.
                if bool(getattr(self.cfg, "dynamic_obstacle_single_pass", True)):
                    self.obstacle_spawn_timer[ids] = 1.0e9
                else:
                    self.obstacle_spawn_timer[ids] = self._sample_dynamic_spawn_delay(len(ids))

        # Current stage: if single-pass is enabled, inactive dynamic obstacles
        # after exit stay inactive until the next environment reset.
        if bool(getattr(self.cfg, "dynamic_obstacle_single_pass", True)):
            inactive_dynamic = is_dynamic & (~self.obstacle_active) & (self.obstacle_spawn_timer < 1.0e8)
        else:
            inactive_dynamic = is_dynamic & (~self.obstacle_active)

        if torch.any(inactive_dynamic):
            ids = torch.nonzero(inactive_dynamic, as_tuple=False).squeeze(-1)
            self.obstacle_spawn_timer[ids] -= dt
            ready = ids[self.obstacle_spawn_timer[ids] <= 0.0]
            if len(ready) > 0:
                self._respawn_dynamic_obstacles(ready)

    def _multi_dynamic_scenario_mask(self) -> torch.Tensor:
        return (
            (self.scenario_ids == SCENARIO_MULTI_DYNAMIC_CROSSING_2)
            | (self.scenario_ids == SCENARIO_MULTI_DYNAMIC_CROSSING_3)
        )

    def _set_multi_obstacles_far_away(self, env_ids: torch.Tensor):
        if not hasattr(self, "multi_obstacle_pos_w"):
            return
        if len(env_ids) <= 0:
            return

        count = int(self.multi_dynamic_obstacle_count)
        base = self.scene.env_origins[env_ids].unsqueeze(1).repeat(1, count, 1)
        offsets = torch.arange(count, device=self.device, dtype=base.dtype).view(1, count)
        base[:, :, 0] += 100.0 + 2.0 * offsets
        base[:, :, 1] += 100.0
        base[:, :, 2] += 0.35

        self.multi_obstacle_pos_w[env_ids] = base
        self.multi_obstacle_vel_w[env_ids] = 0.0
        if hasattr(self, "multi_obstacle_speed_buf"):
            self.multi_obstacle_speed_buf[env_ids] = 0.0
        if hasattr(self, "multi_obstacle_x_offset_buf"):
            self.multi_obstacle_x_offset_buf[env_ids] = 0.0
        self.multi_obstacle_active[env_ids] = False

    def _sync_primary_obstacle_from_multi(self, env_ids: torch.Tensor):
        if not bool(getattr(self, "multi_dynamic_enabled", False)):
            return
        if len(env_ids) <= 0:
            return

        self.obstacle_pos_w[env_ids] = self.multi_obstacle_pos_w[env_ids, 0]
        self.obstacle_vel_w[env_ids] = self.multi_obstacle_vel_w[env_ids, 0]
        self.obstacle_radius_buf[env_ids] = self.multi_obstacle_radius_buf[env_ids, 0]
        self.obstacle_active[env_ids] = self.multi_obstacle_active[env_ids].any(dim=1)

    def _compute_multi_dynamic_collision(self, root_pos: torch.Tensor) -> torch.Tensor:
        if not bool(getattr(self, "multi_dynamic_enabled", False)):
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if not hasattr(self, "multi_obstacle_pos_w"):
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        multi_mask = self._multi_dynamic_scenario_mask()
        if not torch.any(multi_mask):
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        rel_xy = self.multi_obstacle_pos_w[:, :, :2] - root_pos[:, None, :2]
        dist = torch.norm(rel_xy, dim=-1)
        collision_distance = self.multi_obstacle_radius_buf + float(self.cfg.robot_safe_radius) * 0.5
        collision_each = multi_mask[:, None] & self.multi_obstacle_active & (dist < collision_distance)
        return collision_each.any(dim=1)

    def _reset_multi_dynamic_obstacles(self, env_ids: torch.Tensor):
        n = len(env_ids)
        if n <= 0:
            return

        count_max = int(self.multi_dynamic_obstacle_count)
        self._set_multi_obstacles_far_away(env_ids)

        scenario_local = self.scenario_ids[env_ids]
        count_per_env = torch.where(
            scenario_local == SCENARIO_MULTI_DYNAMIC_CROSSING_2,
            torch.full((n,), 2, dtype=torch.long, device=self.device),
            torch.full((n,), 3, dtype=torch.long, device=self.device),
        )
        count_per_env = torch.clamp(count_per_env, min=1, max=count_max)

        # Per-obstacle independent randomization.
        # Shape: [num_reset_envs, num_obstacles]. Do not share radius/speed
        # between obstacles within the same scenario instance.
        radius = float(self.cfg.obstacle_radius_min) + torch.rand((n, count_max), device=self.device) * (
            float(self.cfg.obstacle_radius_max) - float(self.cfg.obstacle_radius_min)
        )
        speed = float(self.cfg.dynamic_obstacle_min_speed) + torch.rand((n, count_max), device=self.device) * (
            float(self.cfg.dynamic_obstacle_max_speed) - float(self.cfg.dynamic_obstacle_min_speed)
        )
        speed = speed * float(getattr(self.cfg, "multi_dynamic_speed_scale", 1.0))

        self.multi_obstacle_radius_buf[env_ids] = radius
        self.multi_obstacle_speed_buf[env_ids] = speed

        mid_x = float(self.cfg.obstacle_mid_x)
        spacing = float(getattr(self.cfg, "multi_dynamic_spacing_x", 0.65))
        spacing_jitter = max(0.0, float(getattr(self.cfg, "multi_dynamic_spacing_x_jitter", 0.0)))
        center_jitter = max(0.0, float(getattr(self.cfg, "multi_dynamic_center_x_jitter", 0.0)))
        min_x_gap = max(0.0, float(getattr(self.cfg, "multi_dynamic_min_x_gap", 0.0)))
        spawn_y_abs = float(self.cfg.road_width) * 0.5 + float(self.cfg.dynamic_obstacle_spawn_y_margin)

        # Template gives interpretable two/three-obstacle layouts, while
        # per-obstacle jitter makes every obstacle's front/back road position
        # independent within the same environment instance.
        base_offsets = torch.tensor([-0.5, 0.5, 0.0], device=self.device)[:count_max] * spacing
        base_sides = torch.tensor([1.0, -1.0, 1.0], device=self.device)[:count_max]

        center_offsets = (torch.rand((n, 1), device=self.device) * 2.0 - 1.0) * center_jitter
        per_obstacle_jitter = (torch.rand((n, count_max), device=self.device) * 2.0 - 1.0) * spacing_jitter
        x_offsets = base_offsets.view(1, count_max) + center_offsets + per_obstacle_jitter

        # Keep active obstacles from collapsing into the same longitudinal band.
        # This is a light geometric guard; it does not synchronize their speeds,
        # radii, or y-crossing directions.
        if min_x_gap > 0.0 and count_max > 1:
            for a, b in ((0, 1), (0, 2), (1, 2)):
                if b >= count_max:
                    continue
                active_pair = (a < count_per_env) & (b < count_per_env)
                if not torch.any(active_pair):
                    continue

                d = x_offsets[:, b] - x_offsets[:, a]
                gap = torch.abs(d)
                too_close = active_pair & (gap < min_x_gap)
                if torch.any(too_close):
                    sign = torch.where(d[too_close] >= 0.0, 1.0, -1.0)
                    push = 0.5 * (min_x_gap - gap[too_close]).clamp_min(0.0)
                    x_offsets[too_close, a] -= sign * push
                    x_offsets[too_close, b] += sign * push

        if hasattr(self, "multi_obstacle_x_offset_buf"):
            self.multi_obstacle_x_offset_buf[env_ids] = x_offsets

        if bool(getattr(self.cfg, "multi_dynamic_random_mirror", True)):
            mirror = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        else:
            mirror = torch.ones(n, device=self.device)

        for j in range(count_max):
            active_j = j < count_per_env
            if not torch.any(active_j):
                continue

            ids_j = env_ids[active_j]
            side_j = base_sides[j] * mirror[active_j]

            if hasattr(self, "multi_obstacle_x_offset_buf"):
                x_j = mid_x + self.multi_obstacle_x_offset_buf[ids_j, j]
            else:
                x_j = torch.full((len(ids_j),), mid_x + float(base_offsets[j]), device=self.device)
            y_j = side_j * spawn_y_abs

            speed_j = self.multi_obstacle_speed_buf[ids_j, j]

            self.multi_obstacle_pos_w[ids_j, j] = self.scene.env_origins[ids_j]
            self.multi_obstacle_pos_w[ids_j, j, 0] += x_j
            self.multi_obstacle_pos_w[ids_j, j, 1] += y_j
            self.multi_obstacle_pos_w[ids_j, j, 2] += 0.35

            self.multi_obstacle_vel_w[ids_j, j] = 0.0
            self.multi_obstacle_vel_w[ids_j, j, 1] = -side_j * speed_j
            self.multi_obstacle_active[ids_j, j] = True

        self.obstacle_spawn_timer[env_ids] = 0.0
        self._sync_primary_obstacle_from_multi(env_ids)

    def _update_multi_dynamic_obstacles(self, dt: float):
        if not hasattr(self, "multi_obstacle_pos_w"):
            return

        multi_mask = self._multi_dynamic_scenario_mask()
        if not torch.any(multi_mask):
            return

        active = self.multi_obstacle_active & multi_mask[:, None]
        if torch.any(active):
            self.multi_obstacle_pos_w = torch.where(
                active[:, :, None],
                self.multi_obstacle_pos_w + self.multi_obstacle_vel_w * float(dt),
                self.multi_obstacle_pos_w,
            )

            local_y = self.multi_obstacle_pos_w[:, :, 1] - self.scene.env_origins[:, None, 1]
            exit_y = float(self.cfg.road_width) * 0.5 + float(self.cfg.dynamic_obstacle_exit_y_margin)
            left_scene = active & (torch.abs(local_y) > exit_y)

            if torch.any(left_scene):
                env_idx, obs_idx = torch.nonzero(left_scene, as_tuple=True)
                self.multi_obstacle_active[env_idx, obs_idx] = False
                self.multi_obstacle_pos_w[env_idx, obs_idx, 0] = self.scene.env_origins[env_idx, 0] + 100.0 + 2.0 * obs_idx.float()
                self.multi_obstacle_pos_w[env_idx, obs_idx, 1] = self.scene.env_origins[env_idx, 1] + 100.0
                self.multi_obstacle_pos_w[env_idx, obs_idx, 2] = self.scene.env_origins[env_idx, 2] + 0.35
                self.multi_obstacle_vel_w[env_idx, obs_idx] = 0.0
                if hasattr(self, "multi_obstacle_speed_buf"):
                    self.multi_obstacle_speed_buf[env_idx, obs_idx] = 0.0
                if hasattr(self, "multi_obstacle_x_offset_buf"):
                    self.multi_obstacle_x_offset_buf[env_idx, obs_idx] = 0.0

        ids = torch.nonzero(multi_mask, as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self._sync_primary_obstacle_from_multi(ids)

    def _sync_obstacle_to_sim(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        root_state = self.obstacle.data.default_root_state[env_ids].clone()
        root_state[:, 0:3] = self.obstacle_pos_w[env_ids]
        root_state[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=self.device)
        root_state[:, 7:10] = self.obstacle_vel_w[env_ids]
        root_state[:, 10:13] = 0.0

        self.obstacle.write_root_pose_to_sim(root_state[:, 0:7], env_ids)
        self.obstacle.write_root_velocity_to_sim(root_state[:, 7:13], env_ids)

        if bool(getattr(self, "multi_dynamic_enabled", False)) and hasattr(self, "extra_obstacles"):
            for extra_idx, extra_obstacle in enumerate(self.extra_obstacles, start=1):
                if extra_idx >= int(self.multi_dynamic_obstacle_count):
                    continue
                extra_root_state = extra_obstacle.data.default_root_state[env_ids].clone()
                extra_root_state[:, 0:3] = self.multi_obstacle_pos_w[env_ids, extra_idx]
                extra_root_state[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=self.device)
                extra_root_state[:, 7:10] = self.multi_obstacle_vel_w[env_ids, extra_idx]
                extra_root_state[:, 10:13] = 0.0
                extra_obstacle.write_root_pose_to_sim(extra_root_state[:, 0:7], env_ids)
                extra_obstacle.write_root_velocity_to_sim(extra_root_state[:, 7:13], env_ids)

    def _debug_print_step(self):
        debug_enabled = self.cfg.debug_print and os.environ.get("HISAF_DEBUG", "0") == "1"
        if not debug_enabled:
            return

        self.debug_step_counter += 1
        interval = max(int(self.cfg.debug_print_interval), 1)
        if self.debug_step_counter % interval != 0:
            return

        env_id = 0
        rel_obstacle_b_dbg = self._world_xy_to_base_xy(
            (self.obstacle_pos_w - self.robot.data.root_pos_w)[:, :2]
        )
        dist_to_obstacle_dbg = torch.norm(
            (self.obstacle_pos_w - self.robot.data.root_pos_w)[:, :2], dim=-1
        )
        obstacle_clearance_dbg = (
            dist_to_obstacle_dbg
            - self.obstacle_radius_buf
            - float(self.cfg.robot_safe_radius)
        )
        print(
            "[HiSAF DEBUG]",
            f"step={self.debug_step_counter}",
            f"scenario={int(self.scenario_ids[env_id].detach().cpu().item())}",
            f"root_pos={self.robot.data.root_pos_w[env_id].detach().cpu().tolist()}",
            f"root_vel={self.robot.data.root_lin_vel_w[env_id].detach().cpu().tolist()}",
            f"action={self.actions[env_id].detach().cpu().tolist()}",
            f"locomotion_cmd={self.locomotion_command_w[env_id].detach().cpu().tolist()}",
            f"bev_sum={float(self.radar_bev_obs[env_id].sum().detach().cpu())}",
            f"vel_obs={self.radar_bev_velocity_obs[env_id].detach().cpu().tolist() if hasattr(self, 'radar_bev_velocity_obs') else None}",
            f"obstacle_active={bool(self.obstacle_active[env_id].detach().cpu().item())}",
            f"obstacle_pos={self.obstacle_pos_w[env_id].detach().cpu().tolist()}",
            f"obstacle_vel={self.obstacle_vel_w[env_id].detach().cpu().tolist()}",
            f"obstacle_radius={float(self.obstacle_radius_buf[env_id].detach().cpu())}",
            f"obstacle_clearance={float(obstacle_clearance_dbg[env_id].detach().cpu())}",
            f"rel_obstacle_b_dbg={rel_obstacle_b_dbg[env_id].detach().cpu().tolist()}",
            f"selected_direction_id={int(self.selected_direction_ids[env_id].detach().cpu().item())}",
            f"selected_yaw_id={int(self.selected_yaw_ids[env_id].detach().cpu().item())}",
            f"spawn_timer={float(self.obstacle_spawn_timer[env_id].detach().cpu())}",
            f"waypoint={self.waypoint_features[env_id].detach().cpu().tolist()}",
        )
