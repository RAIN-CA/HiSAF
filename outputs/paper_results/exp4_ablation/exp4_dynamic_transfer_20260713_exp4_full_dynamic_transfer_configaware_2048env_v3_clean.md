# Exp.4 Model Ablation Summary

Baseline label: `final8000`

| group | model | success | Δsucc pp | collision | Δcoll pp | raw_offroad | fall | reward | Δreward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic_transfer | final8000 | 92.39% | +0.00 | 6.60% | +0.00 | 0.65% | 0.36% | 3.1301884027078435 | +0.000000 |
| dynamic_transfer | ablation_configurable_full | 92.39% | +0.00 | 6.60% | +0.00 | 0.65% | 0.36% | 3.1301884027078435 | +0.000000 |
| dynamic_transfer | ablation_no_velocity_token | 91.45% | -0.94 | 6.58% | -0.02 | 1.09% | 0.88% | 3.088890145475666 | -0.041298 |
| dynamic_transfer | ablation_no_future_rollout | 89.11% | -3.27 | 8.99% | +2.39 | 0.56% | 1.27% | 3.2622700528271182 | +0.132082 |
| dynamic_transfer | ablation_no_goal_cross_attn_decoder | 91.90% | -0.49 | 6.69% | +0.09 | 0.51% | 0.90% | 3.2946007231638452 | +0.164412 |

## Suites

| group | model | suite |
|---|---|---|
| dynamic_transfer | final8000 | suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_final8000 |
| dynamic_transfer | ablation_configurable_full | suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_configurable_full |
| dynamic_transfer | ablation_no_velocity_token | suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_velocity_token |
| dynamic_transfer | ablation_no_future_rollout | suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_future_rollout |
| dynamic_transfer | ablation_no_goal_cross_attn_decoder | suite_20260713_exp4_full_dynamic_transfer_configaware_2048env_v3_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder |
