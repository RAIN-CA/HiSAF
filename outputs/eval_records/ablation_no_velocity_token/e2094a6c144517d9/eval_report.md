# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.902398`
- Total done count: `67733`
- Success rate per done: `0.913203`
- Collision rate per done: `0.055054`
- Out-of-road rate per done: `0.023785`
- Fall rate per done: `0.007958`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.017262 | 8547 | 0.908623 | 0.091260 | 0.000117 | 0.000000 | 0.000000 |
| 2 | 3.059122 | 9141 | 0.813478 | 0.167159 | 0.016300 | 0.003063 | 0.000000 |
| 3 | 3.491103 | 8360 | 0.928110 | 0.040789 | 0.015191 | 0.015909 | 0.000000 |
| 4 | 3.283472 | 8620 | 0.942691 | 0.056148 | 0.000116 | 0.001044 | 0.000000 |
| 5 | 3.696830 | 8062 | 0.903250 | 0.031630 | 0.036343 | 0.028777 | 0.000000 |
| 6 | 2.975637 | 6403 | 0.856786 | 0.000000 | 0.142589 | 0.000625 | 0.000000 |
| 7 | 8.204656 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.491103 | 8360 | 0.928110 | 0.040789 | 0.015191 | 0.015909 | 0.000000 |
