# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.296143`
- Total done count: `36809`
- Success rate per done: `0.920889`
- Collision rate per done: `0.065038`
- Out-of-road rate per done: `0.005216`
- Fall rate per done: `0.008857`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3.210578 | 9212 | 0.863113 | 0.114850 | 0.000868 | 0.021168 | 0.000000 |
| 12 | 3.572748 | 10100 | 0.984059 | 0.006337 | 0.009307 | 0.000297 | 0.000000 |
| 13 | 3.043789 | 8639 | 0.856812 | 0.127445 | 0.003125 | 0.012617 | 0.000000 |
| 14 | 3.357458 | 8858 | 0.971438 | 0.019305 | 0.007112 | 0.002145 | 0.000000 |
