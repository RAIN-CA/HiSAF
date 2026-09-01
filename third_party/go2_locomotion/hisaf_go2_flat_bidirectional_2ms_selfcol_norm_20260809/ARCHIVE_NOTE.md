Go2 flat locomotion — 2 m/s bidirectional, self-collision ENABLED, obs-normalization ENABLED.
Source run: logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-08-09_01-59-25 (stage 2 of 1->2 curriculum)
Final raw checkpoint: model_5998.pt ; exported JIT+ONNX include the obs normalizer (deploy via JIT loader).
Fixes the cat-walk gait (enabled_self_collisions=True) and value-loss inf (actor/critic_obs_normalization=True).
Archived 2026-08-09T02:52:54+08:00.
