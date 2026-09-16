import gymnasium as gym

from . import agents


def _register(id_: str, cfg_entry: str, skrl_cfg: str = "skrl_ppo_cfg.yaml"):
    """Register a task. skrl_cfg selects the agent yaml.

    V7 needs mini_batches=8 (48x48 doubles the activation footprint), but the
    agent subtree is an opaque dict under IsaacLab's hydra integration, so
    `agent.mini_batches=8` on the CLI is rejected with "not in struct". Rather
    than force it with hydra's `+` append -- which would apply silently or not
    at all -- V7 tasks point at their own yaml. The chosen file is echoed in the
    run log, so whether it took effect is visible rather than inferred.
    """
    gym.register(
        id=id_,
        entry_point="hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": cfg_entry,
            "skrl_cfg_entry_point": f"{agents.__name__}:{skrl_cfg}",
        },
    )


_register(
    "Isaac-HiSAF-Go2-Avoidance-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Static-Danger-Start-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceStaticDangerStartEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Clear-Straight-Strict-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceClearStraightStrictEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Dynamic-Algo-Risk-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceDynamicAlgoRiskEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceDynamicTransferVelHistoryEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceMultiDynamicVelHistoryEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-StrongCollision-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryStrongCollisionEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-YieldEscape-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryYieldEscapeEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-YieldEscapeFast-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryYieldEscapeFastEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-YieldEscapeFastIntrudeStop-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryYieldEscapeFastIntrudeStopEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-YieldEscapeFasterIntrudeStop-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryYieldEscapeFasterIntrudeStopEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-FasterIntrudeStopDistractor-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryFasterIntrudeStopDistractorEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-FasterIntrudeStopDistractorGaussianBEV-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryFasterIntrudeStopDistractorGaussianBEVEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-GaussianBEVDangerDecay-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryGaussianBEVDangerDecayEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerDecayNoBackwardEscape-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryDangerDecayNoBackwardEscapeEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveNoBackward-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryDangerActiveNoBackwardEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryDangerActiveStableEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16DiagonalRandomEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17HeadonRandomEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandom-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn18CurveRandomEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStablePose-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryDangerActiveStablePoseEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomPose-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16DiagonalRandomPoseEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomPose-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17HeadonRandomPoseEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomPose-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn18CurveRandomPoseEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStableOracle-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryDangerActiveStableOracleEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16DiagonalRandomOracleEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomOracle-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17HeadonRandomOracleEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomOracle-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn18CurveRandomOracleEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracleCam-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16DiagonalRandomOracleCamEnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomOracleCam-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17HeadonRandomOracleCamEnvCfg",
)

# --- V7 ray-cast front end -------------------------------------------------
# Ray32: front end swapped, geometry untouched (32x32, +-2.0 m, obs 17449), so
# an existing V6/V6.1 checkpoint evaluates directly and the delta measures the
# front-end migration gap. V7: ray cast + 48x48 over +-3.5 m, obs 39209.

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-OracleRay32-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryOracleRay32EnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleRay32-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16OracleRay32EnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleRay32-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17OracleRay32EnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleRay32-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn18OracleRay32EnvCfg",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV7-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryOracleV7EnvCfg",
    "skrl_ppo_v7_cfg.yaml",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV7-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn16OracleV7EnvCfg",
    "skrl_ppo_v7_cfg.yaml",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV7-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn17OracleV7EnvCfg",
    "skrl_ppo_v7_cfg.yaml",
)

_register(
    "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleV7-Direct-v0",
    "hisaf.tasks.direct.go2_avoidance.go2_avoidance_env:Go2AvoidanceVelHistoryScn18OracleV7EnvCfg",
    "skrl_ppo_v7_cfg.yaml",
)


# --- V8 (2026-08-28): LiDAR point-cloud float BEV, +-4 m window, distractor band |y| 2.1..3.3 ---
# Env class + cfgs live in go2_avoidance_v8_env.py (go2_avoidance_env.py untouched).
# String entry points keep this module import-light (no IsaacLab import at registration time).
_V8_MOD = "hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env"


def _register_v8(id_: str, cfg_cls: str, skrl_cfg: str = "skrl_ppo_cfg.yaml"):
    gym.register(
        id=id_,
        entry_point=f"{_V8_MOD}:Go2AvoidanceV8Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_V8_MOD}:{cfg_cls}",
            "skrl_cfg_entry_point": f"{agents.__name__}:{skrl_cfg}",
        },
    )


_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0", "Go2AvoidanceV8OracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV8-Direct-v0", "Go2AvoidanceV8Scn16OracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV8-Direct-v0", "Go2AvoidanceV8Scn17OracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleV8-Direct-v0", "Go2AvoidanceV8Scn18OracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19OracleV8-Direct-v0", "Go2AvoidanceV8Scn19OccludedOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn9OracleV8-Direct-v0", "Go2AvoidanceV8Scn9MultiOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn10OracleV8-Direct-v0", "Go2AvoidanceV8Scn10MultiOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn20OracleV8-Direct-v0", "Go2AvoidanceV8Scn20GatedOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8Godview-Direct-v0", "Go2AvoidanceV8GodviewOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV8Godview-Direct-v0", "Go2AvoidanceV8Scn16GodviewOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV8Godview-Direct-v0", "Go2AvoidanceV8Scn17GodviewOracleEnvCfg")
_register_v8("Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleV8Godview-Direct-v0", "Go2AvoidanceV8Scn18GodviewOracleEnvCfg")
