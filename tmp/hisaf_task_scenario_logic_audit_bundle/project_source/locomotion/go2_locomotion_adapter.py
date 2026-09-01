from __future__ import annotations

from pathlib import Path

import torch


def build_isaaclab_go2_flat_obs(
    robot,
    locomotion_command_b: torch.Tensor,
    last_action: torch.Tensor,
) -> torch.Tensor:
    """Build the 48D observation used by IsaacLab Go2 flat velocity policy.

    Observation order matches the official manager-based Go2 velocity task:

        base_lin_vel_b       3   scale 2.0
        base_ang_vel_b       3   scale 0.25
        projected_gravity_b  3   scale 1.0
        velocity_commands    3   scale 1.0
        joint_pos_rel       12   scale 1.0
        joint_vel_rel       12   scale 0.05
        actions             12   scale 1.0
    """
    joint_pos_rel = robot.data.joint_pos - robot.data.default_joint_pos
    joint_vel_rel = robot.data.joint_vel - robot.data.default_joint_vel

    return torch.cat(
        [
            robot.data.root_lin_vel_b * 2.0,
            robot.data.root_ang_vel_b * 0.25,
            robot.data.projected_gravity_b,
            locomotion_command_b,
            joint_pos_rel,
            joint_vel_rel * 0.05,
            last_action,
        ],
        dim=-1,
    )


class JointPDStandLocomotion:
    def reset(self, env_ids=None):
        pass

    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        del locomotion_command_b
        del last_action
        return torch.zeros_like(robot.data.default_joint_pos)


class IsaacLabOfficialGo2FlatLocomotion:
    """Batch JIT inference wrapper for IsaacLab native Go2 flat locomotion."""

    def __init__(self, policy_path: str | Path, device: str):
        self.policy_path = Path(policy_path).expanduser()
        self.device = device

        if not self.policy_path.exists():
            raise FileNotFoundError(f"Go2 locomotion policy not found: {self.policy_path}")

        self.policy = torch.jit.load(str(self.policy_path), map_location=device)
        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 locomotion JIT policy: {self.policy_path}")

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)
        action = self.policy(obs)
        if isinstance(action, (tuple, list)):
            action = action[0]
        return torch.clamp(action, -1.0, 1.0)
