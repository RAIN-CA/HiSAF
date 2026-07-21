# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8`

## Aggregate

- Mean reward across scenario means: `0.382914`
- Total done count: `84145`
- Success rate per done: `0.536586`
- Collision rate per done: `0.068536`
- Out-of-road rate per done: `0.377788`
- Fall rate per done: `0.017410`
- Timeout rate per done: `0.000071`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.835134 | 10479 | 0.574196 | 0.000000 | 0.425804 | 0.000000 | 0.000000 |
| 2 | 2.551425 | 10557 | 0.477219 | 0.164251 | 0.353320 | 0.005399 | 0.000474 |
| 3 | 3.053864 | 10093 | 0.588428 | 0.037650 | 0.368671 | 0.005945 | 0.000000 |
| 4 | 2.867737 | 10376 | 0.600906 | 0.000000 | 0.399094 | 0.000000 | 0.000000 |
| 5 | 3.231823 | 9920 | 0.569254 | 0.079234 | 0.340726 | 0.011694 | 0.000000 |
| 6 | -1.825500 | 12195 | 0.342353 | 0.203936 | 0.357770 | 0.096105 | 0.000082 |
| 7 | -12.705032 | 10432 | 0.590587 | 0.000000 | 0.409413 | 0.000000 | 0.000000 |
| 8 | 3.053864 | 10093 | 0.588428 | 0.037650 | 0.368671 | 0.005945 | 0.000000 |
