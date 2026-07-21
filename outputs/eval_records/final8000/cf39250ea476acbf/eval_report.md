# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.668284`
- Total done count: `18586`
- Success rate per done: `0.623265`
- Collision rate per done: `0.353008`
- Out-of-road rate per done: `0.017540`
- Fall rate per done: `0.006026`
- Timeout rate per done: `0.000161`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.818521 | 9072 | 0.718144 | 0.265212 | 0.012456 | 0.004189 | 0.000000 |
| 10 | 2.518046 | 9514 | 0.532794 | 0.436725 | 0.022388 | 0.007778 | 0.000315 |
