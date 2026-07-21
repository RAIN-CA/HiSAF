# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.004094`
- Total done count: `34713`
- Success rate per done: `0.890905`
- Collision rate per done: `0.105119`
- Out-of-road rate per done: `0.001440`
- Fall rate per done: `0.002506`
- Timeout rate per done: `0.000029`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.897593 | 8026 | 0.961376 | 0.037628 | 0.000623 | 0.000374 | 0.000000 |
| 12 | 3.151566 | 8749 | 0.998857 | 0.001143 | 0.000000 | 0.000000 | 0.000000 |
| 13 | 2.817482 | 8547 | 0.776296 | 0.214110 | 0.004329 | 0.005148 | 0.000117 |
| 14 | 3.149737 | 9391 | 0.834416 | 0.160473 | 0.000852 | 0.004259 | 0.000000 |
