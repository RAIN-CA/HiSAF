# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `2`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.129696`
- Total done count: `34879`
- Success rate per done: `0.927664`
- Collision rate per done: `0.062072`
- Out-of-road rate per done: `0.006164`
- Fall rate per done: `0.004100`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.993169 | 8367 | 0.917414 | 0.065495 | 0.007530 | 0.009561 | 0.000000 |
| 12 | 3.487489 | 9594 | 0.991661 | 0.008339 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.974145 | 8397 | 0.874003 | 0.112778 | 0.007622 | 0.005597 | 0.000000 |
| 14 | 3.063980 | 8521 | 0.918554 | 0.069241 | 0.010327 | 0.001878 | 0.000000 |
