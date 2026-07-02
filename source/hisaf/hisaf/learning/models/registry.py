import os

from .temporal_gru import HiSAFTemporalGRUSharedModel
from .temporal_lstm import HiSAFTemporalLSTMSharedModel
from .temporal_transformer import HiSAFTemporalTransformerSharedModel
from .temporal_predictive_transformer import HiSAFPredictiveTransformerSharedModel
from .temporal_heatmap_crossattn import HiSAFTemporalHeatmapCrossAttnSharedModel
from .e2e_locomotion import HiSAFE2ELocomotionSharedModel
from .temporal_predictive_lstm import HiSAFPredictiveLSTMSharedModel
from .temporal_predictive_lstm_vel_token import HiSAFPredictiveLSTMVelocityTokenSharedModel


_MODEL_REGISTRY = {
    "gru": HiSAFTemporalGRUSharedModel,
    "temporal_gru": HiSAFTemporalGRUSharedModel,
    "lstm": HiSAFTemporalLSTMSharedModel,
    "temporal_lstm": HiSAFTemporalLSTMSharedModel,
    "transformer": HiSAFTemporalTransformerSharedModel,
    "temporal_transformer": HiSAFTemporalTransformerSharedModel,
    "predictive_transformer": HiSAFPredictiveTransformerSharedModel,
    "temporal_predictive_transformer": HiSAFPredictiveTransformerSharedModel,
    "future_transformer": HiSAFPredictiveTransformerSharedModel,
    "rollout_transformer": HiSAFPredictiveTransformerSharedModel,
    "heatmap_crossattn": HiSAFTemporalHeatmapCrossAttnSharedModel,
    "temporal_heatmap_crossattn": HiSAFTemporalHeatmapCrossAttnSharedModel,
    "go2_e2e_locomotion": HiSAFE2ELocomotionSharedModel,
    "direct_locomotion": HiSAFE2ELocomotionSharedModel,
    "e2e_locomotion": HiSAFE2ELocomotionSharedModel,
    "e2e": HiSAFE2ELocomotionSharedModel,
    "predictive_lstm": HiSAFPredictiveLSTMSharedModel,
    "temporal_predictive_lstm": HiSAFPredictiveLSTMSharedModel,
    "predictive_lstm_vel_token": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "temporal_predictive_lstm_vel_token": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "vel_token_predictive_lstm": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "future_lstm": HiSAFPredictiveLSTMSharedModel,
    "rollout_lstm": HiSAFPredictiveLSTMSharedModel,
}


def get_hisaf_model_class(model_type: str | None = None):
    if model_type is None:
        model_type = os.environ.get("HISAF_MODEL_TYPE", "temporal_transformer")

    key = str(model_type).strip().lower()
    if key not in _MODEL_REGISTRY:
        valid = ", ".join(sorted(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown HISAF_MODEL_TYPE={model_type!r}. Valid options: {valid}")

    return _MODEL_REGISTRY[key]


def make_hisaf_model(observation_space, action_space, device, model_type: str | None = None):
    """Compatibility factory used by scripts/skrl/train.py and scripts/skrl/play.py."""
    model_cls = get_hisaf_model_class(model_type)
    model = model_cls(
        observation_space=observation_space,
        action_space=action_space,
        device=device,
    )
    return model.to(device)
