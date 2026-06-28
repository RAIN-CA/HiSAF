#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

ADAPTER="source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py"
ENV_FILE="source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/strict_loco_loader_debug_${STAMP}"
mkdir -p "$BK"
cp -av "$ADAPTER" "$BK/go2_locomotion_adapter.py.bak"
cp -av "$ENV_FILE" "$BK/go2_avoidance_env.py.bak"

echo "============================================================"
echo "[1/4] Verify current adapter source"
echo "============================================================"
grep -n \
  "class RslRlGo2FlatLocomotion\|ActorCritic signature\|obs_groups\|Trying new ActorCritic API\|Trying old ActorCritic API\|Loaded Go2 RSL-RL locomotion checkpoint" \
  "$ADAPTER" || true

echo
echo "============================================================"
echo "[2/4] Create standalone loader probe"
echo "============================================================"

cat > scripts/hisaf/probe_rslrl_locomotion_loader.py <<'PY'
#!/usr/bin/env python3
from __future__ import annotations

import inspect
import traceback
from pathlib import Path

import torch


CKPT = Path(
    "/home/dion/workplace/HiSAF/hisaf/"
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
PY

chmod +x scripts/hisaf/probe_rslrl_locomotion_loader.py

echo
echo "============================================================"
echo "[3/4] Patch env to support strict locomotion load failure"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = p.read_text()

if "self._strict_loco_load" not in text:
    anchor = "        self._debug_loco_enabled = os.environ.get('HISAF_LOCO_DEBUG', '0') == '1'\n"
    if anchor not in text:
        raise RuntimeError("Cannot find debug_loco_enabled anchor")
    text = text.replace(
        anchor,
        anchor + "        self._strict_loco_load = os.environ.get('HISAF_STRICT_LOCO_LOAD', '0') == '1'\n"
    )

# Make _load_locomotion_policy_if_needed print exact config and raise when strict.
# Patch the broad except inside loader if present.
old = '''        except Exception as exc:
            print(f"[HiSAF][WARN] failed to load RSL-RL locomotion policy {path}: {exc}")
            self.locomotion_policy = JointPDStandLocomotion(self.num_envs, self.device)
'''
new = '''        except Exception as exc:
            import traceback
            print("[HiSAF][ERROR] failed to load RSL-RL locomotion policy")
            print("  path:", path)
            print("  exists:", path.exists() if hasattr(path, "exists") else "unknown")
            print("  exception:", type(exc).__name__, exc)
            traceback.print_exc()
            if os.environ.get("HISAF_STRICT_LOCO_LOAD", "0") == "1":
                raise
            print("[HiSAF][WARN] falling back to JointPDStandLocomotion")
            self.locomotion_policy = JointPDStandLocomotion(self.num_envs, self.device)
'''
if old in text:
    text = text.replace(old, new)
else:
    print("[WARN] exact loader except block not found; dumping loader lines later")

# Add a post-load policy print after loader call if not exists.
if "[HiSAF] locomotion adapter loaded:" not in text:
    anchor = "        self._load_locomotion_policy_if_needed()\n"
    if anchor in text:
        text = text.replace(
            anchor,
            anchor + "        print('[HiSAF] locomotion adapter loaded:', type(self.locomotion_policy).__name__)\n"
        )

p.write_text(text)
print("[OK] patched strict loader debug in env")
PY

echo
echo "============================================================"
echo "[4/4] Static checks"
echo "============================================================"

python -m py_compile \
  scripts/hisaf/probe_rslrl_locomotion_loader.py \
  "$ADAPTER" \
  "$ENV_FILE"

echo "[OK] strict loader debug patch complete"
