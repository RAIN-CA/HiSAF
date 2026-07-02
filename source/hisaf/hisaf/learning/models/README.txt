HiSAF current model family

Active models:
  HISAF_MODEL_TYPE=gru
  HISAF_MODEL_TYPE=lstm
  HISAF_MODEL_TYPE=temporal_transformer

Current architecture:
  Observation = BEV history + current goal polar
  BEV history = 12 x 16 x 16
  Goal = 2D polar state
  Frame encoder maps each BEV frame from 256 to 128 dims
  Goal encoder maps goal from 2 to 64 dims
  The current goal embedding is repeated along the time dimension
  Each temporal token is concat(frame_embedding_t, current_goal_embedding)
  Temporal input shape = [B, 12, 192]
  Temporal encoder is GRU / LSTM / Transformer Encoder
  Final temporal state is concatenated again with current goal embedding
  Actor outputs 16 action logits
  Critic outputs 1 value

Removed from active registry:
  transformer_spatial


Predictive-LSTM velocity-token experiment:
  TASK=Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0
  MODEL_TYPE=temporal_predictive_lstm_vel_token

Observation layout:
  12 * 16 * 16 + 12 * 3 + 2 = 3110
  BEV history newest-first
  velocity history newest-first: [vx_body_norm, vy_body_norm, wz_body_norm]
  waypoint: [goal_dist_norm, goal_heading_norm]

Token rule:
  memory_token_i = BEV_token_i + velocity_token_i + time_embedding_i

Architecture:
  Same as temporal_predictive_lstm:
    history LSTM -> current_obs_hidden
    LSTMCell future self-rollout -> future_hidden
    [current_obs_hidden, future_hidden] -> TransformerDecoder cross-attention
    goal-conditioned policy/value head

Old 3074-dim tasks and checkpoints remain compatible with the old models.
