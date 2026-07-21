# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_configurable`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Action hold: `1`
- Scenarios: `11, 12, 13, 14`

## Aggregate

- Mean reward across scenario means: `3.259042`
- Total done count: `37327`
- Success rate per done: `0.890080`
- Collision rate per done: `0.090631`
- Out-of-road rate per done: `0.006564`
- Fall rate per done: `0.012163`
- Timeout rate per done: `0.000563`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 2.884973 | 9205 | 0.745247 | 0.201086 | 0.018142 | 0.033460 | 0.002064 |
| 12 | 3.581777 | 9875 | 0.997165 | 0.002633 | 0.000000 | 0.000000 | 0.000203 |
| 13 | 3.163275 | 9023 | 0.852599 | 0.129447 | 0.007315 | 0.010639 | 0.000000 |
| 14 | 3.406144 | 9224 | 0.956635 | 0.036644 | 0.001301 | 0.005421 | 0.000000 |
