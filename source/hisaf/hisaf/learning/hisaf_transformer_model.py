from .models.registry import get_hisaf_model_class


class HiSAFTransformerSharedModel:
    def __new__(cls, observation_space, action_space, device):
        model_cls = get_hisaf_model_class()
        return model_cls(
            observation_space=observation_space,
            action_space=action_space,
            device=device,
        )
