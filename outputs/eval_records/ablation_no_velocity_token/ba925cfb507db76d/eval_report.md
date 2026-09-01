# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.907378`
- Total done count: `67777`
- Success rate per done: `0.914101`
- Collision rate per done: `0.055992`
- Out-of-road rate per done: `0.022353`
- Fall rate per done: `0.007510`
- Timeout rate per done: `0.000044`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.014967 | 8562 | 0.907031 | 0.092852 | 0.000117 | 0.000000 | 0.000000 |
| 2 | 3.063034 | 9137 | 0.815913 | 0.166466 | 0.013790 | 0.003831 | 0.000000 |
| 3 | 3.503064 | 8407 | 0.924943 | 0.044368 | 0.015939 | 0.014631 | 0.000119 |
| 4 | 3.288112 | 8613 | 0.941716 | 0.057587 | 0.000232 | 0.000464 | 0.000000 |
| 5 | 3.704058 | 8038 | 0.908435 | 0.029485 | 0.034461 | 0.027494 | 0.000124 |
| 6 | 2.980035 | 6373 | 0.867566 | 0.000000 | 0.131963 | 0.000471 | 0.000000 |
| 7 | 8.202690 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.503064 | 8407 | 0.924943 | 0.044368 | 0.015939 | 0.014631 | 0.000119 |
