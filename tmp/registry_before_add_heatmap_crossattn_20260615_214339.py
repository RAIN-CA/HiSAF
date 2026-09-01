import os

from .temporal_gru import HiSAFTemporalGRUSharedModel
from .temporal_lstm import HiSAFTemporalLSTMSharedModel
from .temporal_transformer import HiSAFTemporalTransformerSharedModel


_MODEL_REGISTRY = {
    "gru": HiSAFTemporalGRUSharedModel,
    "temporal_gru": HiSAFTemporalGRUSharedModel,
    "lstm": HiSAFTemporalLSTMSharedModel,
    "temporal_lstm": HiSAFTemporalLSTMSharedModel,
    "transformer": HiSAFTemporalTransformerSharedModel,
    "temporal_transformer": HiSAFTemporalTransformerSharedModel,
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
