# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `1.509919`
- Total done count: `16730`
- Success rate per done: `0.812791`
- Collision rate per done: `0.161447`
- Out-of-road rate per done: `0.040287`
- Fall rate per done: `0.025523`
- Timeout rate per done: `0.000299`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.579418 | 8315 | 0.858930 | 0.118461 | 0.038966 | 0.022369 | 0.000361 |
| 10 | 1.440421 | 8415 | 0.767201 | 0.203922 | 0.041592 | 0.028639 | 0.000238 |
