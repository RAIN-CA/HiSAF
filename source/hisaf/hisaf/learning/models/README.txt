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
