# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.564005`
- Total done count: `18721`
- Success rate per done: `0.622830`
- Collision rate per done: `0.204743`
- Out-of-road rate per done: `0.149671`
- Fall rate per done: `0.022915`
- Timeout rate per done: `0.000053`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.661830 | 9232 | 0.678401 | 0.147530 | 0.154571 | 0.019497 | 0.000108 |
| 10 | 2.466180 | 9489 | 0.568764 | 0.260407 | 0.144905 | 0.026241 | 0.000000 |
