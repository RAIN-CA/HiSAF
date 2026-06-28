#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "tmp/patch_backups/fix_rslrl_loader_${STAMP}"
cp -av "$ADAPTER" "tmp/patch_backups/fix_rslrl_loader_${STAMP}/go2_locomotion_adapter.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

start = text.index("class RslRlGo2FlatLocomotion:")
new_class = r'''class RslRlGo2FlatLocomotion:
    """Batch inference wrapper for RSL-RL Go2 flat locomotion checkpoints.

    Supports both older RSL-RL ActorCritic API:

        ActorCritic(num_actor_obs=..., num_critic_obs=..., num_actions=...)

    and newer IsaacLab/RSL-RL API:

        ActorCritic(obs=..., obs_groups=..., num_actions=...)

    The 3ms prior was trained with the official IsaacLab Go2 flat velocity
    observation layout:

        48D obs -> 12D normalized joint position action.
    """

    def __init__(self, policy_path: str | Path, device: str):
        self.policy_path = Path(policy_path).expanduser()
        self.device = device

        if not self.policy_path.exists():
            raise FileNotFoundError(f"Go2 RSL-RL locomotion checkpoint not found: {self.policy_path}")

        try:
            from rsl_rl.modules import ActorCritic
        except Exception as exc:
            raise RuntimeError("Failed to import rsl_rl.modules.ActorCritic") from exc

        self.policy = self._build_actor_critic(ActorCritic).to(device)

        checkpoint = torch.load(str(self.policy_path), map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("actor_critic_state_dict")
                or checkpoint.get("policy_state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        # Some checkpoints store the model under a nested key; keep this robust.
        if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]

        missing, unexpected = self.policy.load_state_dict(state_dict, strict=False)
        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 RSL-RL locomotion checkpoint: {self.policy_path}")
        print(f"[HiSAF] RSL-RL locomotion policy class: {type(self.policy).__name__}")
        if missing:
            print(f"[HiSAF][WARN] RSL-RL locomotion missing keys: {missing[:20]}")
        if unexpected:
            print(f"[HiSAF][WARN] RSL-RL locomotion unexpected keys: {unexpected[:20]}")

        # If all actor keys are missing, the loader is not actually usable.
        # Do not silently fall through to a random policy.
        actor_missing = [k for k in missing if k.startswith("actor.")]
        if len(actor_missing) > 0 and len(actor_missing) >= 6:
            raise RuntimeError(
                "RSL-RL locomotion checkpoint did not load actor weights correctly. "
                f"Example missing keys: {actor_missing[:10]}"
            )

    def _build_actor_critic(self, ActorCritic):
        import inspect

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

        # New IsaacLab / RSL-RL API.
        # In this API, obs is a dict of observation dimensions and obs_groups
        # defines which observation entries are used by actor and critic.
        if "obs" in sig.parameters and "obs_groups" in sig.parameters:
            attempts = [
                (
                    {"policy": 48, "critic": 48},
                    {"policy": ["policy"], "critic": ["critic"]},
                ),
                (
                    {"policy": (48,), "critic": (48,)},
                    {"policy": ["policy"], "critic": ["critic"]},
                ),
                (
                    {"policy": 48},
                    {"policy": ["policy"], "critic": ["policy"]},
                ),
                (
                    {"policy": (48,)},
                    {"policy": ["policy"], "critic": ["policy"]},
                ),
            ]

            errors = []
            for obs, obs_groups in attempts:
                try:
                    print(f"[HiSAF] Trying new ActorCritic API with obs={obs}, obs_groups={obs_groups}")
                    return ActorCritic(
                        obs=obs,
                        obs_groups=obs_groups,
                        **common_kwargs,
                    )
                except Exception as exc:
                    errors.append(f"obs={obs}, obs_groups={obs_groups}: {type(exc).__name__}: {exc}")

            raise RuntimeError(
                "Failed to construct RSL-RL ActorCritic with new API. Attempts:\n"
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

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)

        if hasattr(self.policy, "act_inference"):
            action = self.policy.act_inference(obs)
        elif hasattr(self.policy, "actor"):
            action = self.policy.actor(obs)
        else:
            action = self.policy.act(obs)

        if isinstance(action, (tuple, list)):
            action = action[0]

        return torch.clamp(action, -1.0, 1.0)
'''

text = text[:start] + new_class + "\n"
p.write_text(text)
print("[OK] replaced RslRlGo2FlatLocomotion with compatible loader")
PY

python -m py_compile "$ADAPTER"

echo
echo "===== verify patched class ====="
grep -n \
  "class RslRlGo2FlatLocomotion\|ActorCritic signature\|obs_groups\|Trying new ActorCritic API\|Loaded Go2 RSL-RL locomotion checkpoint" \
  "$ADAPTER"

echo
echo "[OK] RSL-RL locomotion loader patch finished"
