# Exp4 model registry

## Available models

| label | model_type | checkpoint | train_config |
|---|---|---|---|
| final8000 | temporal_predictive_lstm_vel_token | logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt | configs/experiments/final_veltoken.yaml |

## Missing models

| label | model_type | train_config |
|---|---|---|
| ablation_configurable_full | temporal_predictive_lstm_configurable | configs/experiments/ablation_configurable_full.yaml |
| ablation_no_velocity_token | temporal_predictive_lstm_configurable | configs/experiments/ablation_no_velocity_token.yaml |
| ablation_no_future_rollout | temporal_predictive_lstm_configurable | configs/experiments/ablation_no_future_rollout.yaml |
