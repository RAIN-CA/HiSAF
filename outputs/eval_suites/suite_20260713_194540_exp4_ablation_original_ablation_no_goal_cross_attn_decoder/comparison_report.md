# HiSAF Cached Evaluation Suite Report

## Run configuration

- `labels=ablation_no_goal_cross_attn_decoder`
- `baseline_label=ablation_no_goal_cross_attn_decoder`
- `task=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0`
- `model_type=temporal_predictive_lstm_configurable`
- `scenarios=1,2,3,4,5,6,7,8`
- `num_envs=2048`
- `steps=1000`
- `action_hold=1`
- `rounds=3`
- `success_road_tolerance_m=0.0`
- `success_multi_dynamic_road_tolerance_m=0.0`
- `success_ignore_out_of_road=0`
- `hard_road_tolerance_m=0.0`
- `multi_dynamic_hard_road_tolerance_m=0.0`
- `multi_dynamic_ignore_out_of_road_termination=0`
- `multi_dynamic_ignore_out_of_road_reward=0`
- `seed_base=42`
- `registry=configs/eval/exp4_model_registry.csv`
- `record_root=outputs/eval_records`
- `suite_root=/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder`
- `force=True`

## Aggregate comparison

| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ablation_no_goal_cross_attn_decoder | 8 | 92.44% | 92.44% | 6.23% | 0.84% | 0.84% | 0.84% | 93.13% | 85.69% | 41.21% | 0.48% | 3.946515 |

## Delta vs `ablation_no_goal_cross_attn_decoder`

| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |
|---|---:|---:|---:|---:|

## Per-scenario success

| scenario | ablation_no_goal_cross_attn_decoder |
|---:|---:|
| 1 | 75.43% |
| 2 | 92.82% |
| 3 | 92.87% |
| 4 | 95.34% |
| 5 | 90.22% |
| 6 | 99.99% |
| 7 | 100.00% |
| 8 | 92.87% |

## Per-scenario collision

| scenario | ablation_no_goal_cross_attn_decoder |
|---:|---:|
| 1 | 23.99% |
| 2 | 7.03% |
| 3 | 4.71% |
| 4 | 4.25% |
| 5 | 5.19% |
| 6 | 0.00% |
| 7 | 0.00% |
| 8 | 4.71% |

## Data files

- Manifest: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder/eval_suite_manifest.csv`
- Raw results: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder/raw_eval_results.csv`
- Per-scenario summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder/per_scenario_summary.csv`
- Aggregate summary: `/home/dion/workplace/HiSAF/hisaf/outputs/eval_suites/suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder/aggregate_summary.csv`
