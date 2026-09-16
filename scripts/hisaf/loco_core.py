"""HiSAF Track-2 locomotion core (pure torch/numpy, ROS-free). Shared by the Orin node and the 3090 check.
Obs (48, raw, the JIT policy normalises internally) = hisaf.locomotion.Go2FlatObsBuilder order:
  root_lin_vel_b(3) | root_ang_vel_b(3) | projected_gravity_b(3) | cmd(3) | joint_pos-default(12) | joint_vel(12) | last_action(12)
Action: target = default + 0.25 * raw (no clip). Joint order = IsaacLab articulation order, loaded from spec.json
(exported by check_loco_spec.py from the simulator) and mapped to the Unitree low-level motor order by NAME."""
from __future__ import annotations
import json, math
import torch

UNITREE_ORDER = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                 "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"]


class LocoSpec:
    def __init__(self, path: str):
        d = json.load(open(path))
        self.joint_names = list(d["joint_names"])                      # IsaacLab (policy) order
        if not sorted(self.joint_names) == sorted(UNITREE_ORDER):
            raise RuntimeError(f"spec joint names {self.joint_names} do not match the Go2 joint set")
        self.iso2uni = [UNITREE_ORDER.index(n) for n in self.joint_names]   # iso index i -> unitree index
        self.uni2iso = [self.joint_names.index(n) for n in UNITREE_ORDER]   # unitree index j -> iso index
        self.default_q = torch.tensor(d["default_joint_pos"], dtype=torch.float32)   # iso order
        self.default_dq = torch.tensor(d.get("default_joint_vel", [0.0] * 12), dtype=torch.float32)
        self.kp = torch.tensor(d["stiffness"], dtype=torch.float32)   # iso order
        self.kd = torch.tensor(d["damping"], dtype=torch.float32)
        self.q_min = torch.tensor(d["joint_pos_min"], dtype=torch.float32)
        self.q_max = torch.tensor(d["joint_pos_max"], dtype=torch.float32)
        self.action_scale = float(d.get("action_scale", 0.25))
        self.obs_dim = int(d.get("obs_dim", 48))

    def iso_from_uni(self, v_uni):   # list/tensor of 12 in unitree order -> tensor in iso order
        v = torch.as_tensor(v_uni, dtype=torch.float32)
        return v[self.uni2iso]

    def uni_from_iso(self, v_iso):   # tensor in iso order -> list of 12 in unitree order
        v = torch.as_tensor(v_iso, dtype=torch.float32)
        return v[self.iso2uni].tolist()


def projected_gravity_b(qw: float, qx: float, qy: float, qz: float) -> torch.Tensor:
    """IsaacLab mdp.projected_gravity: quat_apply_inverse(root_quat_w, (0,0,-1)) = -(third row of R(q))."""
    return torch.tensor([2.0 * (qw * qy - qx * qz), -2.0 * (qw * qx + qy * qz), 2.0 * (qx * qx + qy * qy) - 1.0], dtype=torch.float32)


def build_obs(spec: LocoSpec, lin_vel_b, ang_vel_b, grav_b, cmd, q_iso, dq_iso, last_action) -> torch.Tensor:
    """All args in policy (iso) order; returns [1, 48] raw observation."""
    parts = [torch.as_tensor(lin_vel_b, dtype=torch.float32).reshape(3), torch.as_tensor(ang_vel_b, dtype=torch.float32).reshape(3),
             torch.as_tensor(grav_b, dtype=torch.float32).reshape(3), torch.as_tensor(cmd, dtype=torch.float32).reshape(3),
             torch.as_tensor(q_iso, dtype=torch.float32).reshape(12) - spec.default_q,
             torch.as_tensor(dq_iso, dtype=torch.float32).reshape(12) - spec.default_dq,
             torch.as_tensor(last_action, dtype=torch.float32).reshape(12)]
    obs = torch.cat(parts).reshape(1, -1)
    if not obs.shape[-1] == spec.obs_dim:
        raise RuntimeError(f"obs dim {obs.shape[-1]} vs {spec.obs_dim}")
    return obs


def action_to_target(spec: LocoSpec, raw_action: torch.Tensor) -> torch.Tensor:
    """IsaacLab JointPositionAction: default + scale * raw (no clip), iso order."""
    return spec.default_q + spec.action_scale * torch.as_tensor(raw_action, dtype=torch.float32).reshape(12)


def tilt_deg(qw, qx, qy, qz) -> float:
    g = projected_gravity_b(qw, qx, qy, qz)
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
