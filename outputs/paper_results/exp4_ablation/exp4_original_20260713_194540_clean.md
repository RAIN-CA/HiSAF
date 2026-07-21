# Exp.4 Model Ablation Summary

Baseline label: `final8000`

| group | model | success | Δsucc pp | collision | Δcoll pp | raw_offroad | fall | reward | Δreward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | final8000 | 96.60% | +0.00 | 2.76% | +0.00 | 0.61% | 0.03% | 4.0690730994119075 | +0.000000 |
| original | ablation_configurable_full | 96.60% | +0.00 | 2.76% | +0.00 | 0.61% | 0.03% | 4.0690730994119075 | +0.000000 |
| original | ablation_no_velocity_token | 91.12% | -5.48 | 5.42% | +2.66 | 2.56% | 0.90% | 3.9065666210749477 | -0.162506 |
| original | ablation_no_future_rollout | 97.88% | +1.29 | 1.90% | -0.87 | 0.02% | 0.20% | 4.069280977809627 | +0.000208 |
| original | ablation_no_goal_cross_attn_decoder | 92.44% | -4.15 | 6.23% | +3.47 | 0.84% | 0.48% | 3.9465154313056265 | -0.122558 |

## Suites

| group | model | suite |
|---|---|---|
| original | final8000 | suite_20260713_194540_exp4_ablation_original_final8000 |
| original | ablation_configurable_full | suite_20260713_194540_exp4_ablation_original_ablation_configurable_full |
| original | ablation_no_velocity_token | suite_20260713_194540_exp4_ablation_original_ablation_no_velocity_token |
| original | ablation_no_future_rollout | suite_20260713_194540_exp4_ablation_original_ablation_no_future_rollout |
| original | ablation_no_goal_cross_attn_decoder | suite_20260713_194540_exp4_ablation_original_ablation_no_goal_cross_attn_decoder |
