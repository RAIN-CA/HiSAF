# HiSAF / AsyncViLLA 实验规划与进度追踪

> 建议保存位置：`docs/HISAF_EXPERIMENT_PLAN.md` 或项目根目录 `HISAF_EXPERIMENT_PLAN.md`  
> 用途：每次整理项目代码、上传整理包、继续实现实验前，用于核对当前实验目标、实现进度和待补充代码。

---

## 0. 当前项目定位

HiSAF 当前应定位为：

> **面向目标条件机器狗导航的时序风险感知动态驾驶 policy**  
> A temporal-risk-aware dynamic driving policy for goal-conditioned legged navigation.

它不是通用机械臂 VLA，也不是复杂地形 locomotion foundation policy。更准确的系统关系是：

```text
VLA / VLN / global planner / waypoint planner
    ↓ 低频输出语义目标、路线意图、waypoint 或局部目标点
HiSAF dynamic driving policy
    ↓ 高频闭环处理动态障碍物，输出避障动作 / 速度命令
locomotion controller
    ↓ 保证机器狗稳定执行
Go2 / quadruped robot
```

因此论文主线应强调：

```text
1. 高层模型负责“去哪儿”。
2. HiSAF 负责“目标已知后，如何在动态障碍物持续变化时安全开过去”。
3. HiSAF 的贡献是速度历史、未来风险预测、时序风险建模与高频闭环动态避障。
```

避免把项目写成：

```text
1. 替代通用 VLA。
2. 解决机械臂操作任务。
3. 解决复杂地形 locomotion skill。
4. 主要解决 VLA 推理频率慢的问题。
```

更稳妥的论文表达：

```text
HiSAF complements waypoint-based or VLA/VLN-based legged navigation systems by providing a lightweight, temporal-risk-aware dynamic driving layer after a goal or waypoint has been specified.
```

---

## 1. 当前实验总览

建议最终实验分为 6 组：

| 编号 | 实验名称 | 论文作用 | 当前优先级 | 状态 |
|---|---|---|---|---|
| Exp. 1 | Main Dynamic Avoidance | 证明基础动态避障能力 | 必做 | TODO |
| Exp. 2 | DynamicTransfer | 证明动态环境迁移能力 | 必做 | TODO |
| Exp. 3 | Temporal Risk & Closed-loop Reactivity | 证明时序风险和闭环反应必要性 | 必做 | TODO |
| Exp. 4 | Architecture Ablation | 证明模型组件有效性 | 必做 | TODO |
| Exp. 5 | Long-horizon Waypoint Dynamic Driving | 连接 VLA/VLN/route planner 系统定位 | 强烈建议 | TODO |
| Exp. 6 | Multi-obstacle Stress Test | 压力测试与失败分析 | 辅助 | PARTIAL |

---

## 2. 当前建议实现顺序

### 第一阶段：先补最有论文价值的仿真实验

```text
Step 1: 实现 DynamicTransfer task / scenarios 11–14
Step 2: final8000 zero-shot 评估 DynamicTransfer
Step 3: 实现 action_hold eval 支持
Step 4: 在 DynamicTransfer 上跑 action_hold
Step 5: 实现 temporal degradation eval 支持
Step 6: 补充 min_obstacle_distance / cmd_vy_abs_mean 等指标
```

### 第二阶段：补充模型内部充分性

```text
Step 7: 训练 / 整理 ablation variants
Step 8: full vs ablations on scenarios 1–8
Step 9: full vs ablations on DynamicTransfer
Step 10: full vs ablations on action_hold / temporal degradation
```

### 第三阶段：连接 VLA/VLN/路线规划系统

```text
Step 11: 实现 Long-horizon waypoint dynamic driving
Step 12: sparse waypoint + moving obstacles 评估
Step 13: 对比普通 goal-conditioned policy 与 HiSAF temporal-risk policy
```

### 第四阶段：多障碍物只作为辅助分析

```text
Step 14: 整理 scenario 9/10 multi-obstacle stress test
Step 15: 增加更合理的 road offset 指标
Step 16: 论文中作为 failure analysis / task-constraint conflict
```

---

# Exp. 1: Main Dynamic Avoidance

## 目的

证明最终模型在原始动态避障任务上稳定有效。

## Task

```text
Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0
```

## Scenarios

```text
1,2,3,4,5,6,7,8
```

## Models

| 模型 | 作用 | 状态 |
|---|---|---|
| final8000 | full model 主结果 | 已有 |
| ablation_configurable_full | 可配置 full model 对照 | 待确认 |
| ablation_no_velocity_token | 去除 velocity token | 待评估 |
| ablation_no_future_rollout | 去除 future rollout | 待评估 |
| ablation_no_time_embedding | 去除时间编码 | 可选 |
| ablation_no_transformer_decoder | 去除 decoder 或简化融合 | 可选 |

## Metrics

```text
success_rate
goal_reach_success_rate
collision_rate
out_of_road_rate
fall_rate
reward_mean
near_danger_rate
danger_zone_rate
episode_length / time_to_goal
```

## 当前结果锚点

```text
final8000 on scenarios 1–8:
  success / goal_reach: 93.85%
  collision: 5.74%
  raw_out_of_road: 0.30%
  reward: 3.99
```

## 预期论文结论

```text
HiSAF 在标准动态避障任务中可以保持高目标到达率、低碰撞率和低道路越界率。
```

## 状态 checklist

- [ ] 重新确认 final8000 评估结果。
- [ ] 训练或确认 ablation checkpoints。
- [ ] full vs ablations on scenarios 1–8。
- [ ] 生成主结果表。
- [ ] 写入论文主实验结果。

---

# Exp. 2: DynamicTransfer

## 目的

证明模型不是只记住固定动态障碍物模式，而是能够适应动态环境变化。

当前 multi-dynamic task 容易混入道路几何可行性问题，因此主迁移实验应改为速度、时机、轨迹方向等更干净的动态变化。

## 新 task

```text
Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0
```

## 建议新增 scenarios

| Scenario ID | 名称 | 目的 | 第一阶段是否实现 |
|---|---|---|---|
| 11 | fast_crossing | 障碍物速度更快 | 是 |
| 12 | early_crossing | 障碍物更早侵入路径 | 是 |
| 13 | late_crossing | 障碍物更晚侵入路径 | 是 |
| 14 | diagonal_crossing | 斜向穿越，轨迹方向变化 | 是 |
| 15 | very_fast_crossing | 极端高速 | 可选 |
| 16 | sudden_crossing | 突然出现 / 短预警 | 可选 |

第一阶段先实现：

```text
11 fast_crossing
12 early_crossing
13 late_crossing
14 diagonal_crossing
```

## Evaluation

```text
zero-shot:
  final8000 on scenarios 11–14

ablation:
  full vs no_velocity_token vs no_future_rollout

optional fine-tune:
  DynamicTransfer Stage B
```

## Metrics

```text
success_rate
goal_reach_success_rate
collision_rate
danger_zone_rate
near_danger_rate
min_obstacle_distance
episode_length / time_to_goal
reward_mean
out_of_road_rate
```

## 预期论文结论

```text
HiSAF 对动态障碍物速度、出现时机和运动方向变化具有更好的迁移能力，尤其在 fast / early / diagonal crossing 中体现出速度历史和未来预测的价值。
```

## 代码 patch targets

```text
source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py
source/hisaf/hisaf/tasks/direct/go2_avoidance/__init__.py
test_task.sh
eval.sh
eval_checkpoint_suite.sh
scripts/hisaf/cached_eval_suite.py
scripts/hisaf/export_experiment_config.py
configs/experiments/*.yaml
```

## 状态 checklist

- [ ] 新增 scenario constants。
- [ ] 新增 DynamicTransfer cfg class。
- [ ] 注册新 task id。
- [ ] 支持 scenario 11–14 reset / obstacle behavior。
- [ ] `test_task.sh` smoke。
- [ ] `eval.sh` 支持新 task。
- [ ] `cached_eval_suite.py` 支持新 task。
- [ ] final8000 zero-shot eval。
- [ ] ablation eval。

---

# Exp. 3: Temporal Risk & Closed-loop Reactivity

## 目的

验证底层动态驾驶 policy 是否真的需要高频闭环反应和时序风险信息。

这个实验替代“VLA 更新频率实验”。当前任务中高层只给目标点，底层持续闭环输出动作，因此不应主张 VLA 推理频率是仿真实验中的真实瓶颈。

更准确的主张是：

```text
高层目标可以低频给出；
目标已知后，底层动态避障 policy 必须高频闭环响应移动障碍物。
```

---

## Exp. 3A: Action-hold evaluation

### 设置

评估时不重新训练，只在 eval 中加入 action hold：

```text
action_hold = 1
action_hold = 2
action_hold = 4
action_hold = 8
```

含义：

```text
hold=1: 每一步重新计算动作。
hold=4: 每 4 步才重新计算动作，中间重复上一帧动作。
```

### 评估场景

```text
scenarios 1–8
DynamicTransfer-fast_crossing
DynamicTransfer-early_crossing
DynamicTransfer-diagonal_crossing
```

### Metrics

```text
success_rate
goal_reach_success_rate
collision_rate
danger_zone_rate
near_danger_rate
min_obstacle_distance
reward_mean
```

### 预期结论

```text
动作更新越慢，动态场景中的碰撞率和危险区暴露越高，说明高频闭环反应对于动态障碍物避障是必要的。
```

### Patch targets

```text
scripts/skrl/eval.py
eval.sh
scripts/hisaf/cached_eval_suite.py
eval_checkpoint_suite.sh
```

### 状态 checklist

- [ ] `scripts/skrl/eval.py` 添加 action_hold 参数。
- [ ] eval loop 中重复上一帧动作。
- [ ] `eval.sh` 添加 `ACTION_HOLD` 环境变量。
- [ ] `cached_eval_suite.py` cache key 加入 action_hold。
- [ ] raw / aggregate CSV 加入 action_hold 字段。
- [ ] 跑 hold=1/2/4/8。

---

## Exp. 3B: Temporal input degradation

### 设置

评估时破坏时序输入，测试模型是否真正依赖历史速度和时间顺序。

建议模式：

```text
full
zero_velocity_history
repeat_current_history
shuffle_history_order
no_future_rollout
```

如果实现成本高，第一轮先做：

```text
full
zero_velocity_history
repeat_current_history
```

### 评估场景

```text
normal crossing
fast crossing
early crossing
diagonal crossing
```

### Metrics

```text
success_rate
goal_reach_success_rate
collision_rate
danger_zone_rate
near_danger_rate
reward_mean
min_obstacle_distance
```

### 预期结论

```text
速度历史、时间顺序和未来预测对于动态障碍物避障是必要的；缺少时序信息时，高速或提前穿越场景的碰撞率明显上升。
```

### Patch targets

```text
scripts/skrl/eval.py
eval.sh
scripts/hisaf/cached_eval_suite.py
eval_checkpoint_suite.sh
source/hisaf/hisaf/learning/models/temporal_predictive_lstm_vel_token.py  # 如果需要模型侧支持
```

### 状态 checklist

- [ ] 确认 velocity history 在 observation 中的位置。
- [ ] eval 端添加 degradation mode。
- [ ] 实现 zero history。
- [ ] 实现 repeat current history。
- [ ] 可选：shuffle history order。
- [ ] cache key / CSV 记录 degradation mode。
- [ ] 跑 full vs degraded。

---

## Exp. 3C: Reaction behavior metrics

### 建议新增指标

第一阶段最推荐：

```text
min_obstacle_distance
cmd_vy_abs_mean
```

第二阶段可选：

```text
max_abs_lateral_cmd
first_lateral_action_step
reaction_distance
min_ttc
```

### 预期结论

```text
HiSAF 能在移动障碍物进入危险区前更早产生横向避让动作，并降低最近距离风险和危险区暴露。
```

### Patch targets

```text
source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py
scripts/skrl/eval.py
eval.sh
scripts/hisaf/cached_eval_suite.py
```

### 状态 checklist

- [ ] 添加 min_obstacle_distance。
- [ ] 添加 cmd_vy_abs_mean。
- [ ] 添加 max_abs_lateral_cmd。
- [ ] 可选：first_lateral_action_step。
- [ ] 可选：reaction_distance。
- [ ] 更新 eval CSV / summary / report。

---

# Exp. 4: Architecture Ablation

## 目的

证明模型组件的必要性。

## 对比模型

| 模型 | 目的 | 状态 |
|---|---|---|
| Full HiSAF | 主模型 | 已有 final8000 |
| w/o velocity token | 验证速度历史 | 待评估 |
| w/o future rollout | 验证未来风险预测 | 待评估 |
| w/o time embedding | 验证历史顺序 | 可选 |
| w/o transformer decoder | 验证时序 memory 读取结构 | 可选 |
| simple concat fusion | 简化融合对照 | 可选 |

## 评估场景

```text
Group A:
  scenarios 1–8

Group B:
  DynamicTransfer scenarios 11–14

Group C:
  action_hold / temporal degradation subsets
```

## Metrics

```text
success_rate
goal_reach_success_rate
collision_rate
danger_zone_rate
near_danger_rate
reward_mean
min_obstacle_distance
```

## 预期论文结论

```text
velocity token 提供障碍物运动趋势；
future rollout 提供短期风险预测；
time embedding 保留历史顺序；
transformer decoder 使 goal-conditioned query 能读取时序风险 memory。
```

## 状态 checklist

- [ ] 确认各 ablation config。
- [ ] 确认各 ablation checkpoint。
- [ ] 更新 registry。
- [ ] scenarios 1–8 eval。
- [ ] DynamicTransfer eval。
- [ ] 汇总 ablation 表格。
- [ ] 分析模块贡献。

---

# Exp. 5: Long-horizon Waypoint Dynamic Driving

## 目的

连接 Skill-Nav / NaVILA / VLN / route planner 的系统定位。

要证明：

```text
高层 planner 或 VLA 可以低频输出 waypoint；
HiSAF 在 waypoint 之间持续处理动态障碍物；
因此 HiSAF 可以作为 VLA/VLN 系统的动态驾驶辅助层。
```

## 建议 task / mode

```text
LongHorizonDynamicDriving
```

可以先不新建完整独立 task，而是在现有 env 中加入 long-horizon waypoint mode。

## 实验设置

```text
waypoint_1 -> waypoint_2 -> waypoint_3 -> final_goal

每个 waypoint 之间有移动障碍物穿越。
高层 waypoint 稀疏更新。
底层 HiSAF 持续闭环避障。
```

## Variables

```text
waypoint_spacing = short / medium / long
obstacle_speed = normal / fast
obstacle_timing = normal / early / sudden
```

## Metrics

```text
final_goal_success
waypoint_success_rate
collision_rate
danger_zone_rate
near_danger_rate
out_of_road_rate
path_efficiency
time_to_goal
```

## 预期论文结论

```text
HiSAF can serve as a dynamic driving assistant for waypoint-based or VLA/VLN-generated navigation goals.
```

## Patch targets

```text
source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py
source/hisaf/hisaf/tasks/direct/go2_avoidance/__init__.py
scripts/skrl/eval.py
eval.sh
scripts/hisaf/cached_eval_suite.py
configs/experiments/*.yaml
```

## 状态 checklist

- [ ] 设计 waypoint sequence。
- [ ] 增加 current waypoint tracking。
- [ ] waypoint reached 后自动切换。
- [ ] final goal success 统计。
- [ ] waypoint success rate 统计。
- [ ] path efficiency 统计。
- [ ] 动态障碍物穿插。
- [ ] smoke test。
- [ ] final8000 eval。
- [ ] full vs ablation eval。

---

# Exp. 6: Multi-obstacle Stress Test / Failure Analysis

## 目的

保留多障碍物实验，但定位为压力测试和失败分析，而不是主泛化任务。

当前结果显示：

```text
scenarios 9,10:
  final8000 success: 63.72%
  stageB_no_offroad_x4 success: 81.44%
  final8000 collision: 35.51%
  stageB_no_offroad_x4 collision: 15.79%

scenarios 1–8:
  final8000 success: 93.85%
  stageB_no_offroad_x4 success: 53.95%
  final8000 raw_out_of_road: 0.30%
  stageB_no_offroad_x4 raw_out_of_road: 37.97%
```

解释：

```text
no-offroad Stage B 提升多障碍物目标到达率，但严重破坏原始场景，并诱导大幅横向绕行。
这说明多障碍物窄道路任务包含 task-constraint conflict，不适合作为主泛化实验。
```

## 建议保留评估

```text
Models:
  final8000
  stageB_flexible_x4
  stageB_no_offroad_x4_latest

Scenarios:
  9
  10
  9,10
```

## 指标改进

当前 `offset>5/10/15%` 太低，解释力不足。建议新增：

```text
offset_gt_50pct
offset_gt_75pct
offset_gt_100pct
offset_gt_125pct
max_offset_ratio_mean
max_offset_ratio_p90
max_offset_ratio_p95
raw_out_of_road_ever_rate
```

其中：

```text
offset_gt_100pct:
  横向偏移超过道路半宽，即真正越过原始道路边界。

raw_out_of_road_ever_rate:
  episode 内是否曾经越界，比 done-time off-road 更有解释力。
```

## 状态 checklist

- [x] multi-dynamic task 已有。
- [x] no-offroad Stage B 已有。
- [x] goal_reach / road_offset 基础指标已接入。
- [ ] 新增 offset 50/75/100/125。
- [ ] 新增 max_offset_ratio。
- [ ] 新增 ever_out_of_road。
- [ ] 整理为 failure analysis 表。
- [ ] 不作为主泛化实验。

---

# 3. 外部对比规划

外部对比暂时后置，但论文设计中应保留空间。

建议分两组。

---

## Group 1: Control / Avoidance Baselines

这组适合做数值实验。

| 方法 | 类型 | 作用 |
|---|---|---|
| DWA | 传统 reactive local planner | 经典速度空间避障 |
| ORCA / VO / RVO | 几何动态避碰 | 多智能体速度障碍物避碰 |
| TEB / NMPC | 优化式局部规划 | 轨迹优化 / receding horizon |
| CBF safety filter | 安全约束方法 | 约束安全边界 |
| DRL-VO-inspired | 学习式动态避障 | 最接近动态障碍物 RL baseline |

推荐优先级：

```text
1. DWA
2. ORCA / VO
3. DRL-VO-inspired
4. TEB / NMPC
5. CBF
```

这组对比的论文结论：

```text
相比传统局部避障、几何避碰和一般动态避障 policy，HiSAF 通过速度历史和未来风险预测实现更低碰撞率和更稳定的动态闭环反应。
```

---

## Group 2: Navigation / Legged VLA / VLN / Waypoint Systems

这组主要做系统定位表，不一定直接数值对比。

| 系统类型 | 代表工作 | 与 HiSAF 的关系 |
|---|---|---|
| Legged navigation VLA | NaVILA | 高层 VLA + 实时 locomotion policy |
| Waypoint locomotion interface | Skill-Nav | waypoint 作为 planner 与 locomotion 的接口 |
| Quadruped VLA | QUAR-VLA | 机器狗 VLA 多任务系统 |
| VLM + low-level locomotion | Cross Anything / CAS | 高层 reasoning + 低层 policy |
| Visual navigation foundation policy | ViNT / GNM | goal-conditioned navigation policy |
| Diffusion navigation policy | NoMaD | goal-conditioned diffusion navigation |
| Quadruped visual navigation | ViNL | visual navigation + locomotion over obstacles |

建议对比维度：

```text
是否面向机器狗
是否支持语言 / waypoint / route planning
是否采用高层-低层分层结构
是否关注长距离导航
是否关注复杂地形 locomotion
是否显式建模动态障碍物
是否使用速度历史
是否进行未来风险预测
是否作为动态驾驶辅助 policy
```

这组对比的论文结论：

```text
现有 legged VLA / VLN / waypoint navigation 系统主要关注高层指令理解、waypoint interface、复杂地形 locomotion 或长距离导航。
HiSAF 关注这些系统下游仍然需要的动态驾驶层：给定目标或 waypoint 后，持续感知移动障碍物并进行时序风险感知避障。
```

---

# 4. 每次项目整理时需要核对的内容

## 代码状态

```text
git branch
git commit
git status
shell syntax check
python compile check
env registry check
```

## 实验状态

```text
DynamicTransfer task 是否注册
scenario 11–14 是否可运行
action_hold 是否支持
temporal_degradation 是否支持
new metrics 是否进入 raw/per-scenario/aggregate CSV
ablation registry 是否更新
long-horizon waypoint mode 是否实现
multi-obstacle stress metrics 是否完善
```

## 结果状态

```text
selected_key_metrics.csv
comparison_report.md
aggregate_summary.csv
per_scenario_summary.csv
raw_eval_results.csv
```

## 大文件排除

整理包不要包含：

```text
checkpoints/*.pt
完整 logs/
完整 outputs/
metrics/hisaf_reward_envs.csv
metrics/plots/*.png
preserved_checkpoints/
```

可以保留：

```text
核心代码
configs
registry
selected eval CSV
compact summary
hisaf_train_metrics.csv 或 tail5000
git diff
experiment plan
```

---

# 5. 当前推荐下一步

当前最推荐马上实现：

```text
Experiment 2: DynamicTransfer task
```

第一轮只实现：

```text
11 fast_crossing
12 early_crossing
13 late_crossing
14 diagonal_crossing
```

然后立刻跑：

```text
final8000 zero-shot on scenarios 11–14
```

如果结果显示 full model 在 speed/timing/trajectory shift 中仍有明显优势，论文实验主线就会比 multi-obstacle 更干净、更有说服力。

---

# 6. 进度记录

## 2026-07-10

```text
- 当前项目定位收束为 dynamic driving policy for goal-conditioned legged navigation。
- multi-obstacle 从主泛化实验降级为 stress test / failure analysis。
- 决定新增 DynamicTransfer task。
- 决定用 action_hold 替代 VLA update frequency 实验。
- 决定用 long-horizon waypoint dynamic driving 连接 VLA/VLN/route planner 系统定位。
```

后续每完成一项实验，在这里追加记录。
