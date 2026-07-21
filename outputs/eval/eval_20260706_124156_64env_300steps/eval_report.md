# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_03-29-55_ppo_torch_stageB_multidynamic2_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Scenarios: `9`

## Aggregate

- Mean reward across scenario means: `2.815443`
- Total done count: `64`
- Success rate per done: `0.875000`
- Collision rate per done: `0.062500`
- Out-of-road rate per done: `0.062500`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.815443 | 64 | 0.875000 | 0.062500 | 0.062500 | 0.000000 | 0.000000 |
