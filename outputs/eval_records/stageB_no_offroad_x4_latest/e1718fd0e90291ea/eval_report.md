# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-08_08-03-39_ppo_torch_stageB_mixed_1to8_plus9x4_flexible_anchor_no_offroad_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `1.508053`
- Total done count: `16653`
- Success rate per done: `0.820633`
- Collision rate per done: `0.151144`
- Out-of-road rate per done: `0.040773`
- Fall rate per done: `0.028283`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.584334 | 8286 | 0.866763 | 0.109582 | 0.038016 | 0.023654 | 0.000000 |
| 10 | 1.431772 | 8367 | 0.774949 | 0.192303 | 0.043504 | 0.032867 | 0.000000 |
