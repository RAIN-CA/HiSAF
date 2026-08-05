"""注册REASAN对比实验专用的gym任务,格式严格对齐
hisaf/tasks/direct/go2_avoidance/__init__.py里_register()的写法。

不修改该文件,新建独立注册。entry_point指向新的Go2AvoidanceEnvREASAN
子类,env_cfg_entry_point复用HiSAF已有的Go2AvoidanceVelHistoryEnvCfg
(reasan_lidar字段已在阶段一加入到其基类Go2AvoidanceEnvCfg里,会被继承)。

skrl_cfg_entry_point沿用HiSAF自己的skrl_ppo_cfg.yaml仅为保持kwargs格式
一致(IsaacLab的任务注册/parse_env_cfg等工具可能会检查这个key是否存在),
这条路径下HiSAF自己的skrl agent实际不会被调用,这个yaml的具体内容
无关紧要。
"""

import gymnasium as gym

from hisaf.tasks.direct.go2_avoidance import agents
from hisaf.reasan_compat.go2_avoidance_env_reasan import Go2AvoidanceEnvREASAN  # noqa: F401


gym.register(
    id="Isaac-HiSAF-Go2-Avoidance-REASAN-v0",
    entry_point="hisaf.reasan_compat.go2_avoidance_env_reasan:Go2AvoidanceEnvREASAN",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
