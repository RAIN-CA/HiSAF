# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `9, 10`

## Aggregate

- Mean reward across scenario means: `2.560980`
- Total done count: `18782`
- Success rate per done: `0.618358`
- Collision rate per done: `0.211213`
- Out-of-road rate per done: `0.147908`
- Fall rate per done: `0.022948`
- Timeout rate per done: `0.000000`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2.658192 | 9280 | 0.672737 | 0.155065 | 0.150862 | 0.021444 | 0.000000 |
| 10 | 2.463769 | 9502 | 0.565249 | 0.266049 | 0.145022 | 0.024416 | 0.000000 |
