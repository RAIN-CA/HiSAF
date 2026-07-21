# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `3.724159`
- Total done count: `87718`
- Success rate per done: `0.871326`
- Collision rate per done: `0.120146`
- Out-of-road rate per done: `0.006293`
- Fall rate per done: `0.002189`
- Timeout rate per done: `0.000046`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.081144 | 9221 | 0.837762 | 0.162021 | 0.000000 | 0.000217 | 0.000000 |
| 2 | 3.237770 | 8883 | 0.912304 | 0.073173 | 0.014410 | 0.000113 | 0.000000 |
| 3 | 3.571108 | 8578 | 0.941828 | 0.052810 | 0.002914 | 0.002448 | 0.000000 |
| 4 | 3.606670 | 8217 | 0.945357 | 0.046367 | 0.005476 | 0.002677 | 0.000122 |
| 5 | 3.545847 | 9271 | 0.939273 | 0.059001 | 0.000324 | 0.001402 | 0.000000 |
| 6 | 3.088155 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.203217 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.571108 | 8578 | 0.941828 | 0.052810 | 0.002914 | 0.002448 | 0.000000 |
| 9 | 2.818521 | 9072 | 0.718144 | 0.265212 | 0.012456 | 0.004189 | 0.000000 |
| 10 | 2.518046 | 9514 | 0.532794 | 0.436725 | 0.022388 | 0.007778 | 0.000315 |
