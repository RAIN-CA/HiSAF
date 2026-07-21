# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `4.064762`
- Total done count: `68177`
- Success rate per done: `0.965619`
- Collision rate per done: `0.027707`
- Out-of-road rate per done: `0.006278`
- Fall rate per done: `0.000396`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.166063 | 8654 | 0.933441 | 0.066559 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.321016 | 8821 | 0.943090 | 0.049201 | 0.006915 | 0.000794 | 0.000000 |
| 3 | 3.684856 | 8464 | 0.962784 | 0.025520 | 0.010988 | 0.000709 | 0.000000 |
| 4 | 3.782080 | 8156 | 0.966160 | 0.011648 | 0.022192 | 0.000000 | 0.000000 |
| 5 | 3.607578 | 9234 | 0.961014 | 0.038120 | 0.000000 | 0.000866 | 0.000000 |
| 6 | 3.068431 | 6144 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 8.203217 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.684856 | 8464 | 0.962784 | 0.025520 | 0.010988 | 0.000709 | 0.000000 |
