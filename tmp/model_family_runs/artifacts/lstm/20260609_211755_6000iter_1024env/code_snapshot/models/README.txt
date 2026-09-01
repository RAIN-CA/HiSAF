HiSAF model registry

All train/play/debug model selection should use:

HISAF_MODEL_TYPE=<model>

Supported model types:
- gru
- lstm
- temporal_transformer
- transformer_spatial

Current observation layout:
12 x 16 x 16 BEV history + 2 goal polar features = 3074 dims

The environment stores BEV frames newest-first.
Temporal models internally flip them to oldest -> newest and output from the last hidden/frame state.

Recommended external logs:
tmp/train_<model>_<iterations>iter_<num_envs>env.log
tmp/smoke_<model>_<num_envs>env.log
tmp/debug_<model>_best_s<scenario>.log

Checkpoint directories remain under:
logs/skrl/hisaf_go2_avoidance_direct/<timestamp>_ppo_torch/checkpoints/

Important:
Checkpoints are model-type-specific.
A GRU checkpoint must be played with HISAF_MODEL_TYPE=gru.
An LSTM checkpoint must be played with HISAF_MODEL_TYPE=lstm.
