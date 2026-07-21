# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.854491`
- Total done count: `19452`
- Success rate per done: `0.688001`
- Collision rate per done: `0.120810`
- Out-of-road rate per done: `0.186613`
- Fall rate per done: `0.004935`
- Timeout rate per done: `0.000051`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.972750 | 9703 | 0.741832 | 0.078017 | 0.178811 | 0.001649 | 0.000103 |
| 10 | 2.736232 | 9749 | 0.634424 | 0.163401 | 0.194379 | 0.008206 | 0.000000 |
