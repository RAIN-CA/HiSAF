# Exp.4 Model Ablation Summary

Baseline label: `final8000`

| group | model | success | Δsucc pp | collision | Δcoll pp | raw_offroad | fall | reward | Δreward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic_transfer | final8000 | 92.32% | +0.00 | 6.72% | +0.00 | 0.61% | 0.35% | 3.132712652713371 | +0.000000 |
| dynamic_transfer | ablation_configurable_full | 92.32% | +0.00 | 6.72% | +0.00 | 0.61% | 0.35% | 3.132712652713371 | +0.000000 |
| dynamic_transfer | ablation_no_velocity_token | 91.55% | -0.77 | 6.53% | -0.19 | 1.10% | 0.83% | 3.090708620425314 | -0.042004 |
| dynamic_transfer | ablation_no_future_rollout | 89.22% | -3.10 | 8.94% | +2.22 | 0.53% | 1.24% | 3.2639061641175453 | +0.131194 |
| dynamic_transfer | ablation_no_goal_cross_attn_decoder | 91.90% | -0.41 | 6.71% | -0.01 | 0.49% | 0.90% | 3.296287664274685 | +0.163575 |
| dynamic_transfer | ablation_no_velocity_token_no_future_rollout | 89.67% | -2.65 | 9.96% | +3.24 | 0.13% | 0.24% | 3.009661868687564 | -0.123051 |
| original | final8000 | 96.48% | +0.00 | 2.86% | +0.00 | 0.64% | 0.03% | 4.065412382479136 | +0.000000 |
| original | ablation_configurable_full | 96.48% | +0.00 | 2.86% | +0.00 | 0.64% | 0.03% | 4.065412382479136 | +0.000000 |
| original | ablation_no_velocity_token | 91.04% | -5.43 | 5.43% | +2.58 | 2.71% | 0.81% | 3.9051624824853692 | -0.160250 |
| original | ablation_no_future_rollout | 97.92% | +1.45 | 1.83% | -1.02 | 0.02% | 0.22% | 4.070063677082017 | +0.004651 |
| original | ablation_no_goal_cross_attn_decoder | 92.44% | -4.03 | 6.24% | +3.39 | 0.83% | 0.48% | 3.943125826379362 | -0.122287 |
| original | ablation_no_velocity_token_no_future_rollout | 66.27% | -30.20 | 17.23% | +14.38 | 0.02% | 0.13% | 2.852277764942905 | -1.213135 |

## Suites

| group | model | suite |
|---|---|---|
| dynamic_transfer | final8000 | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_final8000 |
| dynamic_transfer | ablation_configurable_full | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_ablation_configurable_full |
| dynamic_transfer | ablation_no_velocity_token | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_ablation_no_velocity_token |
| dynamic_transfer | ablation_no_future_rollout | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_ablation_no_future_rollout |
| dynamic_transfer | ablation_no_goal_cross_attn_decoder | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_ablation_no_goal_cross_attn_decoder |
| dynamic_transfer | ablation_no_velocity_token_no_future_rollout | suite_reverify_20260731_151044_exp4_ablation_dynamic_transfer_ablation_no_velocity_token_no_future_rollout |
| original | final8000 | suite_reverify_20260731_151044_exp4_ablation_original_final8000 |
| original | ablation_configurable_full | suite_reverify_20260731_151044_exp4_ablation_original_ablation_configurable_full |
| original | ablation_no_velocity_token | suite_reverify_20260731_151044_exp4_ablation_original_ablation_no_velocity_token |
| original | ablation_no_future_rollout | suite_reverify_20260731_151044_exp4_ablation_original_ablation_no_future_rollout |
| original | ablation_no_goal_cross_attn_decoder | suite_reverify_20260731_151044_exp4_ablation_original_ablation_no_goal_cross_attn_decoder |
| original | ablation_no_velocity_token_no_future_rollout | suite_reverify_20260731_151044_exp4_ablation_original_ablation_no_velocity_token_no_future_rollout |
