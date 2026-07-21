# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `1.485143`
- Total done count: `16776`
- Success rate per done: `0.808953`
- Collision rate per done: `0.162315`
- Out-of-road rate per done: `0.043574`
- Fall rate per done: `0.028732`
- Timeout rate per done: `0.000060`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.568362 | 8322 | 0.859409 | 0.116078 | 0.041096 | 0.024513 | 0.000000 |
| 10 | 1.401924 | 8454 | 0.759286 | 0.207831 | 0.046014 | 0.032884 | 0.000118 |
