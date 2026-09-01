import os

from .transformer_spatial import HiSAFSpatialTransformerSharedModel
from .temporal_gru import HiSAFTemporalGRUSharedModel
from .temporal_lstm import HiSAFTemporalLSTMSharedModel
from .temporal_transformer import HiSAFTemporalTransformerSharedModel


MODEL_REGISTRY = {
    "gru": HiSAFTemporalGRUSharedModel,
    "temporal_gru": HiSAFTemporalGRUSharedModel,

    "lstm": HiSAFTemporalLSTMSharedModel,
    "temporal_lstm": HiSAFTemporalLSTMSharedModel,

    "temporal_transformer": HiSAFTemporalTransformerSharedModel,

    "transformer_spatial": HiSAFSpatialTransformerSharedModel,
    "spatial_transformer": HiSAFSpatialTransformerSharedModel,
    "transformer": HiSAFSpatialTransformerSharedModel,
}


def get_hisaf_model_class(model_type: str | None = None):
    model_type = (model_type or os.environ.get("HISAF_MODEL_TYPE", "gru")).strip().lower()
    if model_type not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown HISAF_MODEL_TYPE={model_type!r}. "
            f"Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_type]


def make_hisaf_model(observation_space, action_space, device, model_type: str | None = None):
    cls = get_hisaf_model_class(model_type)
    return cls(
        observation_space=observation_space,
        action_space=action_space,
        device=device,
    )
