#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/fix_rslrl_load_state_return_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py")
text = p.read_text()

old = '''        missing, unexpected = self.policy.load_state_dict(state_dict, strict=False)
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
'''

new = '''        load_result = self.policy.load_state_dict(state_dict, strict=False)

        # RSL-RL / IsaacLab versions differ here:
        # - PyTorch nn.Module returns _IncompatibleKeys(missing_keys, unexpected_keys)
        # - some RSL-RL ActorCritic implementations return bool
        # - some return None
        missing = []
        unexpected = []

        if isinstance(load_result, tuple) and len(load_result) == 2:
            missing, unexpected = load_result
        elif hasattr(load_result, "missing_keys") and hasattr(load_result, "unexpected_keys"):
            missing = list(load_result.missing_keys)
            unexpected = list(load_result.unexpected_keys)
        elif isinstance(load_result, bool):
            print(f"[HiSAF] RSL-RL load_state_dict returned bool: {load_result}")
            if not load_result:
                raise RuntimeError("RSL-RL locomotion load_state_dict returned False")
        elif load_result is None:
            print("[HiSAF] RSL-RL load_state_dict returned None")
        else:
            print(f"[HiSAF][WARN] Unknown load_state_dict return type: {type(load_result)} -> {load_result}")

        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 RSL-RL locomotion checkpoint: {self.policy_path}")
        print(f"[HiSAF] RSL-RL locomotion policy class: {type(self.policy).__name__}")
        if missing:
            print(f"[HiSAF][WARN] RSL-RL locomotion missing keys: {list(missing)[:20]}")
        if unexpected:
            print(f"[HiSAF][WARN] RSL-RL locomotion unexpected keys: {list(unexpected)[:20]}")

        # If PyTorch-style missing keys exist and actor weights are missing,
        # the loader is not actually usable. For bool-return RSL-RL loaders,
        # this check is skipped because the implementation already reported success.
        actor_missing = [k for k in missing if isinstance(k, str) and k.startswith("actor.")]
        if len(actor_missing) > 0 and len(actor_missing) >= 6:
            raise RuntimeError(
                "RSL-RL locomotion checkpoint did not load actor weights correctly. "
                f"Example missing keys: {actor_missing[:10]}"
            )
'''

if old not in text:
    raise RuntimeError("Could not find old load_state_dict block. Show surrounding lines with: grep -n -A35 -B10 'load_state_dict' " + str(p))

text = text.replace(old, new)
p.write_text(text)
print("[OK] patched load_state_dict return handling")
PY

python -m py_compile "$ADAPTER"

grep -n -A45 -B10 \
  "load_result = self.policy.load_state_dict" \
  "$ADAPTER"

echo "[OK] load_state_dict return patch applied"
