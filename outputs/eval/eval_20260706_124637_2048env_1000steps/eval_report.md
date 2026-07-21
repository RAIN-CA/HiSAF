# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9`

## Aggregate

- Mean reward across scenario means: `3.083697`
- Total done count: `8659`
- Success rate per done: `0.893290`
- Collision rate per done: `0.043192`
- Out-of-road rate per done: `0.058090`
- Fall rate per done: `0.005428`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 3.083697 | 8659 | 0.893290 | 0.043192 | 0.058090 | 0.005428 | 0.000000 |
