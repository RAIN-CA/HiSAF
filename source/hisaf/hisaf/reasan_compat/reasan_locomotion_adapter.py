"""加载REASAN原始项目自带的Locomotion checkpoint(未经迁移训练,配合关系
和Filter网络训练时完全一致),复刻go2_filter_env.py里loco_obs的45维拼接
公式与_apply_action()的关节目标计算逻辑。

刻意使用REASAN原始checkpoint(而非REASAN_migrate自己重新训练的loco_migrated),
因为Filter网络的梯度更新只见过这一份Locomotion的响应特性,配合关系需要
保持忠实,不引入"更换了从未配对训练过的执行器"这个额外变量。

不修改HiSAF任何已有代码。
"""

from __future__ import annotations

import torch


class ReasanLocomotionAdapter:
    """REASAN原始Locomotion的推理封装,复刻go2_filter_env.py第349-401行逻辑。"""

    # 与go2_filter_env.py第366行完全一致
    CMD_SCALE = torch.tensor([[2.0, 2.0, 0.25]])
    # 与go2_filter_env_cfg.py action_scale_loco一致(需要在接入时从HiSAF侧
    # 确认default_joint_pos/关节索引后再核对这个值,这里先按REASAN默认0.25填入)
    ACTION_SCALE = 0.25
    # 低通平滑系数,与go2_filter_env.py第400行 *0.8 + *0.2 一致
    SMOOTH_NEW = 0.8
    SMOOTH_OLD = 0.2

    def __init__(self, checkpoint_path: str, num_envs: int, num_joints: int, device: str, robot):
        """robot: HiSAF环境里的Articulation实例(self.robot),用于动态查找
        髋关节索引,和REASAN go2_filter_env.py第114行
        `self._hip_ids_jt, _ = self._robot.find_joints(".*hip.*")` 完全
        同一种做法。两边joint_names顺序已实测确认完全一致
        (FL/FR/RL/RR_hip -> ...thigh -> ...calf),用同一个名称模式匹配,
        结果必然一致,不需要硬编码任何具体索引数字。"""
        self.device = device
        self.num_envs = num_envs
        self.hip_joint_ids, _ = robot.find_joints(".*hip.*")

        self._policy = torch.jit.load(checkpoint_path, map_location=device)
        self._policy.eval()
        for p in self._policy.parameters():
            p.requires_grad_(False)

        h_shape = self._policy.hidden_state.shape
        c_shape = self._policy.cell_state.shape
        self._policy.hidden_state = torch.zeros(h_shape[0], num_envs, h_shape[2], device=device)
        self._policy.cell_state = torch.zeros(c_shape[0], num_envs, c_shape[2], device=device)

        self._cmd_scale = self.CMD_SCALE.to(device)
        self._loco_actions = torch.zeros(num_envs, num_joints, device=device)
        self._prev_loco_actions = torch.zeros(num_envs, num_joints, device=device)

    @torch.inference_mode()
    def step(
        self,
        high_level_cmd: torch.Tensor,  # (num_envs, 3) (vx,vy,wz),来自ReasanFilterModel.act()
        ang_vel_b: torch.Tensor,       # (num_envs, 3) root_com_ang_vel_b
        projected_gravity_b: torch.Tensor,  # (num_envs, 3)
        joint_pos_delta: torch.Tensor,      # (num_envs, 12) joint_pos - default_joint_pos
        joint_vel: torch.Tensor,            # (num_envs, 12) 原始关节速度(未缩放)
        cmd_limits: torch.Tensor,           # (1, 3) 复用ReasanFilterModel.cmd_limits做二次限幅
    ) -> torch.Tensor:
        """复刻go2_filter_env.py第349-367行loco_obs拼接与policy调用。返回joint_pos_target。"""
        loco_obs = torch.cat(
            [
                ang_vel_b * 0.25,
                projected_gravity_b,
                torch.zeros(self.num_envs, 3, device=self.device),  # 占位,随后被覆盖
                joint_pos_delta,
                joint_vel * 0.05,
                self._loco_actions,
            ],
            dim=-1,
        )
        loco_obs[:, 6:9] = high_level_cmd.clamp(min=-cmd_limits, max=cmd_limits) * self._cmd_scale

        self._prev_loco_actions[:] = self._loco_actions
        self._loco_actions = self._policy(loco_obs)

        actions = self._loco_actions * self.SMOOTH_NEW + self._prev_loco_actions * self.SMOOTH_OLD
        action_scaled = actions * self.ACTION_SCALE
        action_scaled[:, self.hip_joint_ids] *= 0.5
        return action_scaled  # 调用方负责 + default_joint_pos 后 set_joint_position_target

    @torch.inference_mode()
    def reset(self, env_ids: torch.Tensor | None = None):
        """同ReasanFilterModel.reset() —— hidden_state/cell_state同样在
        被inference_mode包裹的step()内部重新赋值,必须在inference_mode
        上下文内就地修改,否则报同样的RuntimeError。这是提前修复,防患
        于未然(此前未实际触发,但机制完全相同,必然会在真正reset时暴露)。
        """
        if env_ids is None:
            self._policy.hidden_state.zero_()
            self._policy.cell_state.zero_()
            self._loco_actions.zero_()
            self._prev_loco_actions.zero_()
        else:
            self._policy.hidden_state[:, env_ids, :] = 0.0
            self._policy.cell_state[:, env_ids, :] = 0.0
            self._loco_actions[env_ids] = 0.0
            self._prev_loco_actions[env_ids] = 0.0
