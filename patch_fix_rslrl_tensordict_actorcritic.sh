#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/fix_rslrl_tensordict_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

start = text.index("    def _build_actor_critic(self, ActorCritic):")
end = text.index("    def reset(self, env_ids=None):", start)

new_func = r'''    def _build_actor_critic(self, ActorCritic):
        import inspect
        import torch

        common_kwargs = dict(
            num_actions=12,
            actor_hidden_dims=[128, 128, 128],
            critic_hidden_dims=[128, 128, 128],
            activation="elu",
            init_noise_std=1.0,
            noise_std_type="scalar",
        )

        sig = inspect.signature(ActorCritic)
        print(f"[HiSAF] RSL-RL ActorCritic signature: {sig}")

        # New IsaacLab / RSL-RL API:
        #   ActorCritic(obs: TensorDict, obs_groups: dict[str, list[str]], ...)
        #
        # This API wants a TensorDict sample, not a shape dict. The policy prior
        # observation is 48D and critic observation is also 48D.
        if "obs" in sig.parameters and "obs_groups" in sig.parameters:
            try:
                from tensordict import TensorDict
            except Exception as exc:
                raise RuntimeError(
                    "New RSL-RL ActorCritic API requires tensordict.TensorDict, "
                    "but tensordict import failed."
                ) from exc

            attempts = []

            # Most likely format: no batch dimension, vector leaves.
            attempts.append((
                "tensordict_vector_policy_critic",
                TensorDict(
                    {
                        "policy": torch.zeros(48),
                        "critic": torch.zeros(48),
                    },
                    batch_size=[],
                ),
                {"policy": ["policy"], "critic": ["critic"]},
            ))

            # Some versions prefer a sample with batch dimension.
            attempts.append((
                "tensordict_batched_policy_critic",
                TensorDict(
                    {
                        "policy": torch.zeros(1, 48),
                        "critic": torch.zeros(1, 48),
                    },
                    batch_size=[1],
                ),
                {"policy": ["policy"], "critic": ["critic"]},
            ))

            # Policy-only fallback, actor and critic both read policy obs.
            attempts.append((
                "tensordict_vector_policy_only",
                TensorDict(
                    {
                        "policy": torch.zeros(48),
                    },
                    batch_size=[],
                ),
                {"policy": ["policy"], "critic": ["policy"]},
            ))

            attempts.append((
                "tensordict_batched_policy_only",
                TensorDict(
                    {
                        "policy": torch.zeros(1, 48),
                    },
                    batch_size=[1],
                ),
                {"policy": ["policy"], "critic": ["policy"]},
            ))

            errors = []
            for name, obs, obs_groups in attempts:
                try:
                    print(f"[HiSAF] Trying new ActorCritic API: {name}")
                    print(f"[HiSAF]   obs={obs}")
                    print(f"[HiSAF]   obs_groups={obs_groups}")
                    return ActorCritic(
                        obs=obs,
                        obs_groups=obs_groups,
                        **common_kwargs,
                    )
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")

            raise RuntimeError(
                "Failed to construct RSL-RL ActorCritic with TensorDict API. Attempts:\n"
                + "\n".join(errors)
            )

        # Older RSL-RL API.
        try:
            print("[HiSAF] Trying old ActorCritic API with num_actor_obs / num_critic_obs")
            return ActorCritic(
                num_actor_obs=48,
                num_critic_obs=48,
                **common_kwargs,
            )
        except TypeError:
            print("[HiSAF] Trying older positional ActorCritic API")
            return ActorCritic(
                48,
                48,
                12,
                actor_hidden_dims=[128, 128, 128],
                critic_hidden_dims=[128, 128, 128],
                activation="elu",
                init_noise_std=1.0,
            )

'''

text = text[:start] + new_func + text[end:]
p.write_text(text)

print("[OK] patched _build_actor_critic with TensorDict obs")
PY

python -m py_compile "$ADAPTER"

grep -n \
  "TensorDict\|Trying new ActorCritic API\|tensordict_vector_policy_critic\|obs_groups\|RSL-RL ActorCritic signature" \
  "$ADAPTER"

echo "[OK] TensorDict ActorCritic patch applied"
