# HiSAF 项目交接文档 (V4时代, 2026-08-24)

## 0. 身份与环境
- 项目: HiSAF — 50Hz安全适配器, 插在低频VLA/waypoint与冻结Go2运动控制器之间, ICRA投稿
- 服务器 dion-3090 (RTX3090), conda env_isaaclab, IsaacLab 5.1, skrl 1.4.3
- 代码根: ~/workplace/HiSAF/hisaf (≡ /isaac-sim/workplace/HiSAF/hisaf)
- 助手容器与服务器隔离: 助手给完整可粘贴命令, 用户执行并回贴; 代码核对靠tarball上传
- 观测=12326维(12x1024 BEV newest-first + 12x3 vel + 2 waypoint极坐标), 动作=9维, grid=32(离线加载模型必须 export HISAF_MODEL_GRID_SIZE=32)

## 1. 工作规矩 (血泪换的, 违反必翻车)
1) 锚点补丁: python heredoc + assert计数 + .bak + **显式捕获python退出码**(PATCH_RC), 失败恢复; py_compile在RC检查之后 — 曾因"断言失败但后续py_compile对旧文件打[OK]"假成功骗了两轮
2) 破坏性命令(rm)只许硬编码精确路径, 永不 ls|head 动态取值 — 曾双粘贴误删bevsup-v2整个run目录(final靠归档幸存, 中间ckpt永久丢失)
3) 装饰器陷阱: 在def前插代码必须查上方有无@decorator(@hydra_task_config) — py_compile抓不住, 会静默启动即死
4) 空行陷阱: 锚点必须逐字节含空行; str_replace零命中=重新上传文件, 不猜
5) cfg生效值只信实例化打印或静态MRO追链, 不信人眼读继承 — 曾把训练速度0.90-1.90误判为0.30-1.20、collision权重35误判为10
6) **tmux规矩(新)**: 助手的命令块永不包含tmux创建/附着; 需要tmux时用文字提示用户先手动 tmux new 再粘贴单条命令; 长评估链一律封装成脚本文件
7) 评估json的 steps=800 是CLI上限不是实际步数; 真实执行步数=policy_query_count; Scn16/17/18 task类默认速度有陷阱, 评估永远显式传 env.dynamic_obstacle_min/max_speed
8) 多场景评估必须每场景独立OS子进程(eval.sh模式), 否则挂死

## 2. 代际时间线与关键结论
- **v1** (2048env, 真实reward: collision=35): 探针证明future_frame_head是死支路(r≈0, 15万样本); reward经济学教出"抢先通过"; joint(最简)最安全4.6%, nogoal意外全场最佳(第一次信号)
- **v2/bevsup**: 自定义HiSAFPPOBEVSup用真实未来帧监督激活预测头(r(P,F|C)=0.68-0.87含斜向OOD), 但行为不变(bevsup≡noroll 13.2%) → 激励是瓶颈
- **v3**: reward-v3(collision 80/danger 12/near 16/decay 0.2, 前进侧不动) + 场景池1-8,15,16(4/5改带符号加速度变速, 出生速度与符号关联) + multitoken + 占用加权loss(β=3) + 1024env。bevsup3碰撞7.5 vs noroll3 15.8(scn16), 11.3 vs 20.6(scn18弧线OOD); scn17迎面双崩(时间预算门控: 慢速0.5-0.9下优势恢复) → **nogoal3三场景统治(4.2/45.2/9.9)** → 晋升
- **V4** (=原nogoal配置): goal-free rollout + multitoken常开 + **content-seeded readout**(decoder query=归一化token均值, goal只在decoder后与decision_hidden拼接进post-MLP, "goal-informed action, not goal-guided attention")。单文件 hisaf_model_v4.py, 类属性驱动(HAS_ROLLOUT/USE_GOAL_QUERY/USE_ATTN_READOUT), 93键族谱互载, strict load已验证(actions=9, 1.125M params)
- **round3已完成训练**: v4_nosup_s42, v4_noroll_s42, v4_noattn_s42, v4_full_s43, v4_full_s44 (全部归档outputs/paper_results/)

## 3. 终表数据 (速度0.90-1.90, 3评估seed; 碰撞%)
| 模型 | scn16分布内 | scn17迎面 | scn18弧线OOD | scn17慢速0.5-0.9 |
|---|---|---|---|---|
| **V4-noroll** | **0.7** (succ 99.2!) | 52.8 | **4.6** | **22.1** |
| V4-noattn | 4.3 | 55.2 | 6.9 | 35.0 |
| V4-full s42/s43/s44 | 4.2/8.3/3.9 | 45.2/53.6/41.2 | 9.9/12.8/6.9 | 29.5/36.4/27.0 |
| V4-nosup | 8.9 | 57.1 | 11.9 | 22.7 |
| V4-goalseeded(=full_v3) | 7.5 | 56.6 | 11.3 | 29.2 |
| legacy-noroll(goal-attn) | 15.8 | 59.3 | 20.6 | 45.9 |
- **种子噪声尺**: V4-full三训练种子σ≈2.5点(scn16) — 监督/注意力效应都在噪声带内; **rollout移除是唯一带外效应**
- timeout全线≈0; goalseeded/legacy在慢速17的episode被800步上限右删失(保守迹象), v4家族~273步快而不怂
- **第三次叙事反转**: V4-noroll(反应式+均值读出, 12帧history-LSTM完整保留)全面称王 — 三代一致模式: **每砍一条"想未来/想目标"的通路, 安全升一级** (joint→nogoal→noroll)。机制假说: 趋势估计能力住在history-LSTM, rollout的5个想象token在均值query里稀释当前感知(1/6权重)并注入PPO塑形的冒险倾向

## 4. 悬而未决的王座问题 (下个会话第一优先级)
- v4noroll是单训练种子, 0.7可能是好抽签。**steel-man种子 v4noroll:43/44 状态未知** — 交接前用户未确认是否点火
- 先查: `cat outputs/paper_results/v3_round3_status.txt; tmux ls; ls outputs/paper_results/ | grep v4_noroll`
- 未点则(用户手动 tmux new -s r4seeds 后粘): `conda activate env_isaaclab && cd ~/workplace/HiSAF/hisaf && QUEUE="v4noroll:43 v4noroll:44" bash scripts/hisaf/train_v3_round3.sh` (14h)
- 裁决: seeds落0.5-2.5 → V4-NoRoll加冕, 论文重构为"复杂性即风险/愿望通道逐条切除"; 落回4-8 → 抽签, 全家噪声带内平局

## 5. 待办队列 (王座裁决后按序)
1) 评估补齐: v4noroll s43/44的三场景+慢速17 (run_v3_matrix.sh传MODELS即可, 需先在脚本加ckpt条目, 模式照抄v4full43)
2) `python3 scripts/hisaf/summarize_v4_final.py` 出修正版终表(真实步长+噪声尺, 已落盘本仓库)
3) v4_nosup探针(场景3+16, 预期r≈0, 锁死"监督=预测能力唯一来源"): eval_bevsup.py + HISAF_PROBE_ROLLOUT=1 HISAF_PROBE_STRIDE=5 + ckpt=v4_nosup
4) attention权重分析(v4_full ckpt上抽6-token cross-attn分布, 配noattn消融双面印证读出机制)
5) 论文: 主表+噪声尺表+"愿望通道切除"叙事; scn17时间门控解离节; 监督重定位为可解释性(r=0.8世界模型+可视化); 披露: 1024vs2048跨代、真实训练速度0.9-1.9(旧0.3-1.2表=低速OOD)、消融单训练种子、noattn死参数0.2M、goalseeded复用full_v3权重
6) 老账: scn18头朝上渲染图定性(预测轨迹是否顺弧弯, outputs/v3_eval/rollout_viz/scn18/rendered/) — 论文Figure的门; REASAN baseline信息挖掘(find -iname '*reasan*') — baseline对比的门; 轨迹实验run_scn16_trajectory.sh(v1激励锐化证据, 叙事转向后降为可选)

## 6. 文件地图 (本包内)
- 模型: source/.../models/{hisaf_model_v4.py(V4四类+注册), temporal_predictive_lstm_vel_token_goalfree.py(含piggyback import+nogoal开关), temporal_predictive_lstm_configurable.py(legacy-noroll加载), temporal_predictive_lstm_vel_token.py, base.py, registry.py}
- 训练: scripts/skrl/train_bevsup.py(BEVSup agent: stride配对+done屏蔽+占用加权; 注册序修复); scripts/hisaf/train_v3_round3.sh(QUEUE驱动+复制式归档+断点续跑)
- 评估: scripts/skrl/eval.py(探针: stride+dump+warmup/间隔/运动闸门), eval_bevsup.py/play_bevsup.py垫片, play_bevsup.sh(NOGOAL/MULTITOKEN), scripts/hisaf/{run_v3_matrix.sh(v4全家), run_v4_final_eval.sh, summarize_v4_final.py, render_rollout_viz.py(头朝上hud)}
- 环境: go2_avoidance_env.py(场景4/5变速+场景18弧线双符号反解), task __init__.py(Scn18注册)
- 归档索引: outputs/paper_results/{V4_NAME_MAP.md, v3_round3_status.txt}; checkpoint不入包, 见STATUS_AT_HANDOFF.txt清单
- 评估数据: eval_json/(matrix与slowdiag全部json, 可直接重汇总), probe_json/(各代探针结果)
