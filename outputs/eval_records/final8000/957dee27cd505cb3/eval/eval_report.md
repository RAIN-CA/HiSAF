# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.070094`
- Total done count: `68189`
- Success rate per done: `0.965742`
- Collision rate per done: `0.028626`
- Out-of-road rate per done: `0.005338`
- Fall rate per done: `0.000293`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.165401 | 8682 | 0.930431 | 0.069454 | 0.000000 | 0.000115 | 0.000000 |
| 2 | 3.323038 | 8844 | 0.944821 | 0.049638 | 0.005201 | 0.000339 | 0.000000 |
| 3 | 3.697668 | 8448 | 0.964015 | 0.025923 | 0.009470 | 0.000592 | 0.000000 |
| 4 | 3.793506 | 8148 | 0.971281 | 0.009327 | 0.019269 | 0.000123 | 0.000000 |
| 5 | 3.604340 | 9235 | 0.956470 | 0.042880 | 0.000108 | 0.000541 | 0.000000 |
| 6 | 3.069694 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.209435 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.697668 | 8448 | 0.964015 | 0.025923 | 0.009470 | 0.000592 | 0.000000 |
