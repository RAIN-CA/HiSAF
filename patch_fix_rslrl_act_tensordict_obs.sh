#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/fix_rslrl_act_tensordict_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

# Add an inference mode flag after self.policy creation/load block area if missing.
if "self._use_tensordict_obs" not in text:
    text = text.replace(
        "        self.policy = self._build_actor_critic(ActorCritic).to(device)\n",
        "        self.policy = self._build_actor_critic(ActorCritic).to(device)\n"
        "        self._use_tensordict_obs = hasattr(self.policy, 'obs_groups')\n"
    )

old = '''    @torch.no_grad()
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

new = '''    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs_tensor = build_isaaclab_go2_flat_obs(robot, locomotion_command_b, last_action)

        # New IsaacLab/RSL-RL ActorCritic stores obs_groups and expects a TensorDict
        # at inference time. Old RSL-RL expects a plain Tensor.
        obs = obs_tensor
        if getattr(self, "_use_tensordict_obs", False):
            try:
                from tensordict import TensorDict
            except Exception as exc:
                raise RuntimeError("RSL-RL ActorCritic expects TensorDict obs, but tensordict import failed") from exc

            obs_groups = getattr(self.policy, "obs_groups", {})
            td = {}

            # Construct leaves for whatever groups the ActorCritic asks for.
            required_keys = set()
            for group_keys in obs_groups.values():
                for key in group_keys:
                    required_keys.add(key)

            if not required_keys:
                required_keys = {"policy"}

            for key in required_keys:
                td[key] = obs_tensor

            obs = TensorDict(td, batch_size=[obs_tensor.shape[0]], device=obs_tensor.device)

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

if old not in text:
    raise RuntimeError("Could not find old RslRlGo2FlatLocomotion.act block")

text = text.replace(old, new)
p.write_text(text)
print("[OK] patched RslRlGo2FlatLocomotion.act to pass TensorDict obs")
PY

python -m py_compile "$ADAPTER"

grep -n -A55 -B8 \
  "def act(self, robot, locomotion_command_b" \
  "$ADAPTER"

echo "[OK] act TensorDict obs patch applied"
