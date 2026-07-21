# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.845934`
- Total done count: `19377`
- Success rate per done: `0.684678`
- Collision rate per done: `0.123290`
- Out-of-road rate per done: `0.186407`
- Fall rate per done: `0.006245`
- Timeout rate per done: `0.000052`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.975066 | 9592 | 0.748019 | 0.074229 | 0.174625 | 0.003545 | 0.000000 |
| 10 | 2.716803 | 9785 | 0.622586 | 0.171385 | 0.197956 | 0.008891 | 0.000102 |
