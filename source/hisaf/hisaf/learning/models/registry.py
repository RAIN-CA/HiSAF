import os

from .temporal_predictive_lstm_vel_token import HiSAFPredictiveLSTMVelocityTokenSharedModel
from .temporal_predictive_lstm_configurable import HiSAFConfigurablePredictiveLSTMSharedModel


_MODEL_REGISTRY = {
    "final": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "veltoken_final": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "predictive_lstm_vel_token": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "temporal_predictive_lstm_vel_token": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "vel_token_predictive_lstm": HiSAFPredictiveLSTMVelocityTokenSharedModel,
    "configurable": HiSAFConfigurablePredictiveLSTMSharedModel,
    "ablation": HiSAFConfigurablePredictiveLSTMSharedModel,
    "predictive_lstm_configurable": HiSAFConfigurablePredictiveLSTMSharedModel,
    "temporal_predictive_lstm_configurable": HiSAFConfigurablePredictiveLSTMSharedModel,
}


def get_hisaf_model_class(model_type: str | None = None):
    if model_type is None:
        model_type = os.environ.get("HISAF_MODEL_TYPE", "temporal_predictive_lstm_vel_token")

    key = str(model_type).strip().lower()
    if key not in _MODEL_REGISTRY:
        valid = ", ".join(sorted(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown HISAF_MODEL_TYPE={model_type!r}. Valid options: {valid}")

    return _MODEL_REGISTRY[key]


def make_hisaf_model(observation_space, action_space, device, model_type: str | None = None):
    model_cls = get_hisaf_model_class(model_type)
    model = model_cls(
        observation_space=observation_space,
        action_space=action_space,
        device=device,
    )
    return model.to(device)
