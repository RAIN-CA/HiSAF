# HiSAF Go2 Flat Bidirectional 1m/s Locomotion Prior

Source run:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_01-53-16_bidirectional_1ms_4096env_20000iter

Best checkpoint:
logs/rsl_rl/hisaf_go2_flat_locomotion_basic/2026-06-23_01-53-16_bidirectional_1ms_4096env_20000iter/model_19999.pt

Stored as:
third_party/go2_locomotion/hisaf_go2_flat_bidirectional_1ms_20000iter_20260623/checkpoints/best.pt

Task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-v0

Play task:
Isaac-HiSAF-Go2-Flat-Locomotion-Basic-1ms-Play-v0

Training:
- RSL-RL PPO
- 4096 envs
- 20000 iterations
- bidirectional velocity command
- lin_vel_x = [-1.0, 1.0]
- lin_vel_y = [-0.6, 0.6]
- ang_vel_z = [-1.0, 1.0]

Observation:
48D official Go2 locomotion policy observation

Action:
12D joint position action

Status:
Manually checked in play. Behavior accepted as 1m/s locomotion prior.
