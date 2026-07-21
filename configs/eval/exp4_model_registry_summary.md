# Exp4 model registry

## Available models

| label | model_type | checkpoint | train_config |
|---|---|---|---|
| final8000 | temporal_predictive_lstm_vel_token | logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt | configs/experiments/final_veltoken.yaml |
| ablation_configurable_full | temporal_predictive_lstm_configurable | logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_10-52-01_ppo_torch_ablation_configurable_full_8000/checkpoints/best_agent.pt | configs/experiments/ablation_configurable_full.yaml |
| ablation_no_velocity_token | temporal_predictive_lstm_configurable | logs/skrl/hisaf_go2_avoidance_direct/2026-07-11_11-45-07_ppo_torch_ablation_no_velocity_token_8000/checkpoints/best_agent.pt | configs/experiments/ablation_no_velocity_token.yaml |
| ablation_no_future_rollout | temporal_predictive_lstm_configurable | logs/skrl/hisaf_go2_avoidance_direct/2026-07-12_21-39-05_ppo_torch_ablation_no_future_rollout_8000/checkpoints/best_agent.pt | configs/experiments/ablation_no_future_rollout.yaml |
| ablation_no_goal_cross_attn_decoder | temporal_predictive_lstm_configurable | logs/skrl/hisaf_go2_avoidance_direct/2026-07-13_07-25-53_ppo_torch_ablation_no_goal_cross_attn_decoder_8000/checkpoints/best_agent.pt | configs/experiments/ablation_no_goal_cross_attn_decoder.yaml |
| ablation_no_velocity_token_no_future_rollout | temporal_predictive_lstm_configurable | logs/skrl/hisaf_go2_avoidance_direct/2026-07-18_18-43-50_ppo_torch_ablation_no_velocity_token_no_future_rollout_8000/checkpoints/best_agent.pt | configs/experiments/ablation_no_velocity_token_no_future_rollout.yaml |

## Missing models

| label | model_type | train_config |
|---|---|---|
