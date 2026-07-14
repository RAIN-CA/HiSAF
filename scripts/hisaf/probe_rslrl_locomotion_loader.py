#!/usr/bin/env python3
from __future__ import annotations

import inspect
import traceback
from pathlib import Path

import torch


CKPT = Path(
    "/root/autodl-tmp/workspace/HiSAF/"
    "third_party/go2_locomotion/"
    "hisaf_go2_flat_bidirectional_3ms_best_model48750_20260624/"
    "checkpoints/best.pt"
)


def main():
    print("============================================================")
    print("[HiSAF] Probe RSL-RL locomotion loader")
    print("checkpoint:", CKPT)
    print("checkpoint_exists:", CKPT.exists())
    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    print("============================================================")

    from rsl_rl.modules import ActorCritic

    print("ActorCritic:", ActorCritic)
    print("ActorCritic signature:", inspect.signature(ActorCritic))

    ckpt = torch.load(str(CKPT), map_location="cuda:0" if torch.cuda.is_available() else "cpu", weights_only=False)
    print("checkpoint type:", type(ckpt))
    if isinstance(ckpt, dict):
        print("checkpoint top keys:", list(ckpt.keys())[:30])
        sd = (
            ckpt.get("model_state_dict")
            or ckpt.get("actor_critic_state_dict")
            or ckpt.get("policy_state_dict")
            or ckpt
        )
    else:
        sd = ckpt

    if isinstance(sd, dict):
        print("state_dict num keys:", len(sd))
        print("state_dict first keys:", list(sd.keys())[:40])
    else:
        print("state_dict type:", type(sd))

    sig = inspect.signature(ActorCritic)
    common_kwargs = dict(
        num_actions=12,
        actor_hidden_dims=[128, 128, 128],
        critic_hidden_dims=[128, 128, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type="scalar",
    )

    attempts = []

    if "obs" in sig.parameters and "obs_groups" in sig.parameters:
        attempts.extend([
            dict(
                name="new_api_policy_critic_int",
                kwargs=dict(
                    obs={"policy": 48, "critic": 48},
                    obs_groups={"policy": ["policy"], "critic": ["critic"]},
                    **common_kwargs,
                ),
            ),
            dict(
                name="new_api_policy_critic_tuple",
                kwargs=dict(
                    obs={"policy": (48,), "critic": (48,)},
                    obs_groups={"policy": ["policy"], "critic": ["critic"]},
                    **common_kwargs,
                ),
            ),
            dict(
                name="new_api_policy_only_int",
                kwargs=dict(
                    obs={"policy": 48},
                    obs_groups={"policy": ["policy"], "critic": ["policy"]},
                    **common_kwargs,
                ),
            ),
            dict(
                name="new_api_policy_only_tuple",
                kwargs=dict(
                    obs={"policy": (48,)},
                    obs_groups={"policy": ["policy"], "critic": ["policy"]},
                    **common_kwargs,
                ),
            ),
        ])

    attempts.extend([
        dict(
            name="old_api_keyword",
            kwargs=dict(
                num_actor_obs=48,
                num_critic_obs=48,
                **common_kwargs,
            ),
        ),
    ])

    for attempt in attempts:
        name = attempt["name"]
        kwargs = attempt["kwargs"]
        print()
        print("------------------------------------------------------------")
        print("TRY:", name)
        print("kwargs:", kwargs)
        try:
            model = ActorCritic(**kwargs)
            print("constructed:", model)

            missing, unexpected = model.load_state_dict(sd, strict=False)
            print("load_state_dict missing:", missing[:50])
            print("load_state_dict unexpected:", unexpected[:50])

            actor_keys = [k for k in model.state_dict().keys() if k.startswith("actor")]
            loaded_actor_like = [k for k in sd.keys() if isinstance(sd, dict) and ("actor" in k or "mlp" in k or "policy" in k)]
            print("model actor keys first:", actor_keys[:20])
            print("checkpoint actor-like keys first:", loaded_actor_like[:20])

            model.eval()
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
            obs = torch.zeros((2, 48), device=device)

            if hasattr(model, "act_inference"):
                action = model.act_inference(obs)
            elif hasattr(model, "actor"):
                action = model.actor(obs)
            else:
                action = model.act(obs)

            if isinstance(action, (tuple, list)):
                action = action[0]

            print("ACTION shape:", tuple(action.shape))
            print("ACTION absmax:", float(action.abs().max().detach().cpu()))
            print("ACTION first:", action[0].detach().cpu().tolist())
            print("SUCCESS:", name)
            return

        except Exception as exc:
            print("FAILED:", name, type(exc).__name__, exc)
            traceback.print_exc()

    raise RuntimeError("All ActorCritic construction attempts failed.")


if __name__ == "__main__":
    main()
