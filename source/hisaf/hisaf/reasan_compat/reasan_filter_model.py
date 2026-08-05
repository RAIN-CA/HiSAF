"""加载REASAN Filter决策网络的导出checkpoint(exported_for_hisaf.pt),
暴露简单的act(proprio_obs, ray_obs) -> (vx, vy, wz)接口。

不修改HiSAF任何已有代码,是REASAN对比实验专用的新增模块。

已实测确认的接口约定(见scripts/export_filter_actor_for_hisaf.py导出时的
输出,以及ActorCriticRecurrentRay.act_inference()源码):
    proprio_obs: (batch, 12)  本体感知,顺序与go2_filter_env.py._get_observations()
                              一致: [ang_vel_b*0.25(3), projected_gravity_b(3),
                              cmd_buffer(3), high_actions(3)]
    ray_obs:     (batch, 180) actor_ray,3圈水平LiDAR取每角度最近距离,
                              /3.0归一化,对应ReasanRay3x180PatternCfg
    输出:         (batch, 3)   连续(vx, vy, wz),训练时限幅范围是
                              _cmd_limits=[2.5, 1.5, 3.0]
    RNN隐藏状态由模块内部buffer自管理(h_state/c_state),调用
    reset_hidden_states()重置,不需要调用方显式传递。
"""

from __future__ import annotations

import torch


class ReasanFilterModel:
    """REASAN Filter策略的推理封装,批量维度可动态调整。"""

    def __init__(self, checkpoint_path: str, num_envs: int, device: str):
        self.device = device
        self.num_envs = num_envs

        self._model = torch.jit.load(checkpoint_path, map_location=device)
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)

        # 导出模型的h_state/c_state默认batch=1,这里重新分配成num_envs
        h_shape = self._model.h_state.shape
        c_shape = self._model.c_state.shape
        self._model.h_state = torch.zeros(h_shape[0], num_envs, h_shape[2], device=device)
        self._model.c_state = torch.zeros(c_shape[0], num_envs, c_shape[2], device=device)

        # cmd_limits: 训练时对高层输出的限幅范围,和go2_filter_env.py
        # 第123行 self._cmd_limits = torch.tensor([[2.5, 1.5, 3.0]]) 完全一致。
        # 这里只做限幅,不做额外缩放 —— 输出直接就是(vx, vy, wz)物理速度值。
        self.cmd_limits = torch.tensor([[2.5, 1.5, 3.0]], device=device)

    @torch.inference_mode()
    def act(self, proprio_obs: torch.Tensor, ray_obs: torch.Tensor) -> torch.Tensor:
        """proprio_obs: (num_envs, 12), ray_obs: (num_envs, 180) -> (num_envs, 3) (vx,vy,wz)"""
        raw_action = self._model(proprio_obs, ray_obs)
        return raw_action.clamp(min=-self.cmd_limits, max=self.cmd_limits)

    @torch.inference_mode()
    def reset(self, env_ids: torch.Tensor | None = None):
        """重置指定环境(或全部)的RNN隐藏状态。

        必须包在inference_mode()里 —— h_state/c_state是在act()(同样被
        inference_mode包裹)内部通过self.h_state=h_out重新赋值出来的,
        因此是"推理张量",只能在inference_mode上下文内被就地修改,
        否则会报RuntimeError: Inplace update to inference tensor outside
        InferenceMode is not allowed。这个bug只有在真正触发环境reset时
        才会暴露,之前较短的冒烟测试从未真正跑完一个episode,没有触发过。
        """
        if env_ids is None:
            self._model.h_state.zero_()
            self._model.c_state.zero_()
        else:
            self._model.h_state[:, env_ids, :] = 0.0
            self._model.c_state[:, env_ids, :] = 0.0
