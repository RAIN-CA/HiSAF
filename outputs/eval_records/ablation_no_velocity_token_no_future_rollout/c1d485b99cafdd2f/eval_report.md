# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.009504`
- Total done count: `34697`
- Success rate per done: `0.894515`
- Collision rate per done: `0.101796`
- Out-of-road rate per done: `0.001470`
- Fall rate per done: `0.002219`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.907200 | 8012 | 0.970419 | 0.027958 | 0.000749 | 0.000874 | 0.000000 |
| 12 | 3.164625 | 8794 | 0.999318 | 0.000682 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.814876 | 8529 | 0.776410 | 0.214562 | 0.004221 | 0.004807 | 0.000000 |
| 14 | 3.151315 | 9362 | 0.838710 | 0.157231 | 0.000961 | 0.003098 | 0.000000 |
