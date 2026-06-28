#!/usr/bin/env python3
import torch

# Direction table in current Go2AvoidanceEnv:
# 0: forward
# 1: backward
# 2: +y
# 3: -y
# 4: forward +y
# 5: backward +y
# 6: forward -y
# 7: backward -y
# 8: stop

direction_ids = torch.arange(9)

avoid_left_selected = (direction_ids == 2) | (direction_ids == 4) | (direction_ids == 5)
avoid_right_selected = (direction_ids == 3) | (direction_ids == 6) | (direction_ids == 7)
lateral_or_diagonal_selected = avoid_left_selected | avoid_right_selected
pure_forward_selected = direction_ids == 0

min_obstacle_y = 0.15

def compute(obstacle_y: float):
    rel_obstacle_y = torch.full((9,), obstacle_y)

    obs_left_b = rel_obstacle_y > min_obstacle_y
    obs_right_b = rel_obstacle_y < -min_obstacle_y

    avoidance_zone_state = torch.ones(9, dtype=torch.bool)
    directional_avoid_state = avoidance_zone_state & (obs_left_b | obs_right_b)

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

    avoidance_zone_lateral_reward = (
        avoidance_zone_state & lateral_or_diagonal_selected
    ).float()

    forward_blocked_penalty = (
        avoidance_zone_state & pure_forward_selected
    ).float()

    print("=" * 80)
    print(f"obstacle_y = {obstacle_y:+.2f}")
    print("Assumption:")
    print("  obstacle_y > 0 => obstacle on robot-left, should avoid right (-y): ids 3,6,7")
    print("  obstacle_y < 0 => obstacle on robot-right, should avoid left (+y): ids 2,4,5")
    print()
    print("id | meaning        | dir_reward | wrong_penalty | lateral_reward | forward_penalty")
    meanings = {
        0: "forward",
        1: "backward",
        2: "+y",
        3: "-y",
        4: "forward +y",
        5: "backward +y",
        6: "forward -y",
        7: "backward -y",
        8: "stop",
    }
    for i in range(9):
        print(
            f"{i:2d} | {meanings[i]:14s} | "
            f"{directional_avoid_reward[i].item():10.1f} | "
            f"{directional_wrong_side_penalty[i].item():13.1f} | "
            f"{avoidance_zone_lateral_reward[i].item():14.1f} | "
            f"{forward_blocked_penalty[i].item():15.1f}"
        )

    good = torch.nonzero(directional_avoid_reward > 0.5).squeeze(-1).tolist()
    bad = torch.nonzero(directional_wrong_side_penalty > 0.5).squeeze(-1).tolist()
    print()
    print("reward ids:", good)
    print("wrong-side penalty ids:", bad)

compute(+0.80)
compute(-0.80)
compute(0.00)
