from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception as exc:
    raise SystemExit(f"PyYAML is required to load experiment configs: {exc}") from exc


def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = data
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def as_bool01(value: Any) -> str:
    return "1" if bool(value) else "0"


def as_csv(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(x) for x in value)
    return str(value)


def emit_default(var: str, value: Any):
    if value is None:
        return
    text = as_csv(value)
    print(f'export {var}="${{{var}:-{shlex.quote(text)}}}"')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    parser.add_argument("mode", nargs="?", default="train", choices=["train", "play", "eval"])
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    with cfg_path.open("r") as f:
        cfg = yaml.safe_load(f) or {}

    emit_default("HISAF_EXPERIMENT_CONFIG", str(cfg_path))

    experiment_name = get_nested(cfg, "experiment.name")
    experiment_suffix = get_nested(cfg, "experiment.suffix", experiment_name)

    task_id = get_nested(cfg, "task.id")
    scenarios = get_nested(cfg, "task.scenarios")
    model_type = get_nested(cfg, "model.type")
    reward_profile = get_nested(cfg, "reward.profile")

    emit_default("TASK", task_id)
    emit_default("MODEL_TYPE", model_type)
    emit_default("HISAF_MODEL_TYPE", model_type)

    temporal_history_len = get_nested(cfg, "task.radar_bev_history_len", get_nested(cfg, "model.history_len"))
    emit_default("HISAF_MODEL_HISTORY_LEN", get_nested(cfg, "model.history_len"))
    emit_default("HISAF_RADAR_BEV_HISTORY_LEN", temporal_history_len)
    emit_default("HISAF_MODEL_FUTURE_STEPS", get_nested(cfg, "model.future_steps"))
    emit_default("HISAF_MODEL_VELOCITY_DIM", get_nested(cfg, "model.velocity_dim"))
    emit_default("HISAF_MODEL_VELOCITY_FUSION", get_nested(cfg, "model.velocity_fusion"))
    emit_default("HISAF_MODEL_D_MODEL", get_nested(cfg, "model.d_model"))
    emit_default("HISAF_MODEL_NHEAD", get_nested(cfg, "model.nhead"))
    emit_default("HISAF_MODEL_GOAL_EMBED_DIM", get_nested(cfg, "model.goal_embed_dim"))
    emit_default("HISAF_MODEL_HEAD_HIDDEN_DIM", get_nested(cfg, "model.head_hidden_dim"))
    emit_default("HISAF_MODEL_USE_VELOCITY_TOKEN", as_bool01(get_nested(cfg, "model.use_velocity_token", True)))
    emit_default("HISAF_MODEL_USE_TIME_EMBEDDING", as_bool01(get_nested(cfg, "model.use_time_embedding", True)))
    emit_default("HISAF_MODEL_USE_FUTURE_ROLLOUT", as_bool01(get_nested(cfg, "model.use_future_rollout", True)))
    emit_default("HISAF_MODEL_USE_TRANSFORMER_DECODER", as_bool01(get_nested(cfg, "model.use_transformer_decoder", True)))
    emit_default("HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER", as_bool01(get_nested(cfg, "model.use_goal_cross_attn_decoder", True)))

    emit_default("HISAF_REWARD_PROFILE", reward_profile)
    emit_default("REWARD_PROFILE", reward_profile)

    overrides = get_nested(cfg, "overrides", {}) or {}

    emit_default(
        "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION",
        as_bool01(get_nested(overrides, "multi_dynamic_ignore_out_of_road_termination"))
        if "multi_dynamic_ignore_out_of_road_termination" in overrides else None,
    )
    emit_default(
        "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD",
        as_bool01(get_nested(overrides, "multi_dynamic_ignore_out_of_road_reward"))
        if "multi_dynamic_ignore_out_of_road_reward" in overrides else None,
    )
    emit_default(
        "SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M",
        get_nested(overrides, "success_multi_dynamic_road_tolerance_m"),
    )
    emit_default(
        "MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M",
        get_nested(overrides, "multi_dynamic_hard_road_tolerance_m"),
    )

    checkpoint = get_nested(cfg, "checkpoint.path")
    emit_default("CHECKPOINT", checkpoint)
    emit_default("HISAF_CHECKPOINT", checkpoint)

    if args.mode == "train":
        emit_default("NUM_ENVS", get_nested(cfg, "training.num_envs"))
        emit_default("MAX_ITERATIONS", get_nested(cfg, "training.max_iterations"))
        emit_default("STAGE_A_ITERS", get_nested(cfg, "training.max_iterations"))
        emit_default("STAGE_B_ITERS", get_nested(cfg, "training.stage_b_iterations"))

        emit_default("STAGE_A_SCENARIOS", scenarios)
        emit_default("STAGE_B_SCENARIOS", get_nested(cfg, "training.stage_b_scenarios", scenarios))
        emit_default("HISAF_ENABLED_SCENARIOS", scenarios)

        emit_default("HISAF_EXPERIMENT_SUFFIX", experiment_suffix)
        emit_default("STAGE_A_SUFFIX", experiment_suffix)
        emit_default("STAGE_B_SUFFIX", get_nested(cfg, "training.stage_b_suffix"))
        emit_default("HISAF_METRICS_CSV", as_bool01(get_nested(cfg, "training.metrics_csv", True)))
        emit_default("HISAF_REWARD_ENV_CSV", as_bool01(get_nested(cfg, "training.reward_env_csv", True)))

    elif args.mode == "play":
        emit_default("NUM_ENVS", get_nested(cfg, "play.num_envs"))
        emit_default("MAX_STEPS", get_nested(cfg, "play.max_steps"))

    elif args.mode == "eval":
        emit_default("NUM_ENVS", get_nested(cfg, "eval.num_envs"))
        emit_default("EVAL_STEPS", get_nested(cfg, "eval.steps"))
        emit_default("SCENARIOS", get_nested(cfg, "eval.scenarios", scenarios))
        emit_default("SEED", get_nested(cfg, "eval.seed"))


if __name__ == "__main__":
    main()
