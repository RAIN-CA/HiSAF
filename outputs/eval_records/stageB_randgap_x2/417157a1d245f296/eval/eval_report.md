# HiSAF Evaluation Report

- Task: `Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0`
- Model type: `temporal_predictive_lstm_vel_token`
- Checkpoint: `/isaac-sim/workplace/HiSAF/hisaf/logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt`
- Num envs: `2048`
- Steps per scenario: `1000`
- Scenarios: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10`

## Aggregate

- Mean reward across scenario means: `1.700390`
- Total done count: `88563`
- Success rate per done: `0.795242`
- Collision rate per done: `0.113253`
- Out-of-road rate per done: `0.072999`
- Fall rate per done: `0.018134`
- Timeout rate per done: `0.000553`

## Per-scenario summary

| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.213213 | 8520 | 0.954225 | 0.000000 | 0.045775 | 0.000000 | 0.000000 |
| 2 | 2.289279 | 8227 | 0.656497 | 0.324420 | 0.004376 | 0.009238 | 0.005713 |
| 3 | 3.181323 | 8975 | 0.849694 | 0.056936 | 0.080446 | 0.013036 | 0.000000 |
| 4 | 3.317370 | 8194 | 0.999756 | 0.000244 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 2.985336 | 9212 | 0.698111 | 0.109965 | 0.164785 | 0.027681 | 0.000000 |
| 6 | -0.059161 | 9547 | 0.751126 | 0.156175 | 0.028805 | 0.064104 | 0.000105 |
| 7 | -6.232796 | 8192 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 3.181323 | 8975 | 0.849694 | 0.056936 | 0.080446 | 0.013036 | 0.000000 |
| 9 | 2.661830 | 9232 | 0.678401 | 0.147530 | 0.154571 | 0.019497 | 0.000108 |
| 10 | 2.466180 | 9489 | 0.568764 | 0.260407 | 0.144905 | 0.026241 | 0.000000 |
