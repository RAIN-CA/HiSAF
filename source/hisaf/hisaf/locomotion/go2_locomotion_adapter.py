from __future__ import annotations

"""Compatibility shim.

The maintained implementation lives in go2_official_bridge.py.
Keep this file because older HiSAF scripts import go2_locomotion_adapter.py.
"""

from .go2_official_bridge import (
    GO2_FLAT_LOCOMOTION_SPEC,
    Go2FlatLocomotionSpec,
    Go2FlatObsBuilder,
    Go2OfficialJointPositionActionBridge,
    IsaacLabOfficialGo2FlatLocomotion,
    JointPDStandLocomotion,
    RslRlGo2FlatLocomotion,
    build_isaaclab_go2_flat_obs,
)

__all__ = [
    "GO2_FLAT_LOCOMOTION_SPEC",
    "Go2FlatLocomotionSpec",
    "Go2FlatObsBuilder",
    "Go2OfficialJointPositionActionBridge",
    "IsaacLabOfficialGo2FlatLocomotion",
    "JointPDStandLocomotion",
    "RslRlGo2FlatLocomotion",
    "build_isaaclab_go2_flat_obs",
]
