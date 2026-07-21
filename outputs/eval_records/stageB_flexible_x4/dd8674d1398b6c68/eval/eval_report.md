# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.839705`
- Total done count: `19458`
- Success rate per done: `0.680029`
- Collision rate per done: `0.118769`
- Out-of-road rate per done: `0.196115`
- Fall rate per done: `0.005653`
- Timeout rate per done: `0.000257`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.954203 | 9699 | 0.731931 | 0.072688 | 0.193525 | 0.002371 | 0.000103 |
| 10 | 2.725206 | 9759 | 0.628446 | 0.164566 | 0.198688 | 0.008915 | 0.000410 |
