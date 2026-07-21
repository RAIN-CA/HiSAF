# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `2.848899`
- Total done count: `62133`
- Success rate per done: `0.788422`
- Collision rate per done: `0.161428`
- Out-of-road rate per done: `0.000274`
- Fall rate per done: `0.001432`
- Timeout rate per done: `0.048461`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.248168 | 2902 | 0.207099 | 0.483460 | 0.000000 | 0.002757 | 0.307030 |
| 2 | 2.756496 | 8370 | 0.869176 | 0.121983 | 0.000119 | 0.000119 | 0.008602 |
| 3 | 3.066457 | 9633 | 0.799647 | 0.198173 | 0.000519 | 0.001661 | 0.000000 |
| 4 | 3.057023 | 9659 | 0.792939 | 0.205818 | 0.000104 | 0.001139 | 0.000000 |
| 5 | 3.089118 | 9627 | 0.810844 | 0.184793 | 0.000519 | 0.003843 | 0.000000 |
| 6 | -0.702110 | 2069 | 0.000000 | 0.010150 | 0.000000 | 0.000000 | 0.989850 |
| 7 | 8.209580 | 10240 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.066457 | 9633 | 0.799647 | 0.198173 | 0.000519 | 0.001661 | 0.000000 |
