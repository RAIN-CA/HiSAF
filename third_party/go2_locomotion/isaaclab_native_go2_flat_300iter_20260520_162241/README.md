# IsaacLab Native Go2 Flat Velocity Locomotion

Source task:

```text
Isaac-Velocity-Flat-Unitree-Go2-v0
```

Training note:

```text
300 iterations, official IsaacLab Go2 flat velocity locomotion task
```

Original run directory:

```text
/isaac-sim/workplace/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-05-18_18-44-14
```

Original checkpoint:

```text
/isaac-sim/workplace/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-05-18_18-44-14/model_50.pt
```

Saved checkpoint:

```text
/home/dion/workplace/HiSAF/hisaf/third_party/go2_locomotion/isaaclab_native_go2_flat_300iter_20260520_162241/checkpoints/model_latest.pt
```

Command interface:

```text
[vx_body, vy_body, wz_body]
```

Meaning:

- vx_body: forward/backward velocity in robot base frame
- vy_body: lateral velocity in robot base frame
- wz_body: yaw angular velocity

This policy is saved as a frozen low-level locomotion controller for HiSAF.
