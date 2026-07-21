# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `4`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.126267`
- Total done count: `34826`
- Success rate per done: `0.929248`
- Collision rate per done: `0.061075`
- Out-of-road rate per done: `0.005973`
- Fall rate per done: `0.003675`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.994382 | 8336 | 0.921305 | 0.067538 | 0.004319 | 0.006838 | 0.000000 |
| 12 | 3.501627 | 9720 | 0.980864 | 0.019033 | 0.000103 | 0.000000 | 0.000000 |
| 13 | 2.955223 | 8337 | 0.880173 | 0.105913 | 0.007797 | 0.005997 | 0.000120 |
| 14 | 3.053836 | 8433 | 0.926124 | 0.058817 | 0.012570 | 0.002490 | 0.000000 |
