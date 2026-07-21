# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.905575`
- Total done count: `67752`
- Success rate per done: `0.913346`
- Collision rate per done: `0.055821`
- Out-of-road rate per done: `0.021948`
- Fall rate per done: `0.008871`
- Timeout rate per done: `0.000015`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.005524 | 8565 | 0.901459 | 0.098424 | 0.000000 | 0.000000 | 0.000117 |
| 2 | 3.059874 | 9191 | 0.806223 | 0.174301 | 0.014579 | 0.004896 | 0.000000 |
| 3 | 3.497275 | 8367 | 0.926019 | 0.039441 | 0.017689 | 0.016852 | 0.000000 |
| 4 | 3.293616 | 8586 | 0.946075 | 0.052294 | 0.000349 | 0.001281 | 0.000000 |
| 5 | 3.693780 | 8063 | 0.905246 | 0.028277 | 0.034478 | 0.031998 | 0.000000 |
| 6 | 2.987818 | 6373 | 0.877452 | 0.000000 | 0.121764 | 0.000785 | 0.000000 |
| 7 | 8.209435 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.497275 | 8367 | 0.926019 | 0.039441 | 0.017689 | 0.016852 | 0.000000 |
