# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.852165`
- Total done count: `19388`
- Success rate per done: `0.689808`
- Collision rate per done: `0.117960`
- Out-of-road rate per done: `0.187178`
- Fall rate per done: `0.005364`
- Timeout rate per done: `0.000103`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.964278 | 9646 | 0.741758 | 0.072776 | 0.183185 | 0.002384 | 0.000104 |
| 10 | 2.740053 | 9742 | 0.638370 | 0.162698 | 0.191131 | 0.008315 | 0.000103 |
