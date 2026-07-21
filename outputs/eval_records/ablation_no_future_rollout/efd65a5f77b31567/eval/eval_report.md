# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Action hold: `1`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `3.838700`
- Total done count: `512`
- Success rate per done: `0.996094`
- Collision rate per done: `0.003906`
- Out-of-road rate per done: `0.000000`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.043647 | 64 | 0.968750 | 0.031250 | 0.000000 | 0.000000 | 0.000000 |
| 2 | 3.139841 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 3 | 3.236179 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 4 | 3.243162 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 3.228145 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 6 | 3.640570 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 7 | 7.941878 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.236179 | 64 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
