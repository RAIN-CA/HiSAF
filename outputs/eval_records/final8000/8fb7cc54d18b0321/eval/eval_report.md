# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `2.941897`
- Total done count: `259`
- Success rate per done: `0.930502`
- Collision rate per done: `0.065637`
- Out-of-road rate per done: `0.000000`
- Fall rate per done: `0.003861`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.834098 | 64 | 0.906250 | 0.078125 | 0.000000 | 0.015625 | 0.000000 |
| 12 | 3.104180 | 67 | 0.955224 | 0.044776 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.916960 | 64 | 0.921875 | 0.078125 | 0.000000 | 0.000000 | 0.000000 |
| 14 | 2.912351 | 64 | 0.937500 | 0.062500 | 0.000000 | 0.000000 | 0.000000 |
