# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-07_01-09-22_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `64`
- Steps per scenario: `300`
- Scenarios: `9`

## Aggregate

- Mean reward across scenario means: `2.706460`
- Total done count: `67`
- Success rate per done: `0.761194`
- Collision rate per done: `0.074627`
- Out-of-road rate per done: `0.164179`
- Fall rate per done: `0.000000`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.706460 | 67 | 0.761194 | 0.074627 | 0.164179 | 0.000000 | 0.000000 |
