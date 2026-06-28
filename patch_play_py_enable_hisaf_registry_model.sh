#!/usr/bin/env bash
set -euo pipefail

cd /home/dion/workplace/HiSAF/hisaf

PLAY_PY="scripts/skrl/play.py"
STAMP="$(date +%Y%m%d_%H%M%S)"
BK="tmp/patch_backups/play_py_hisaf_registry_model_${STAMP}"
mkdir -p "$BK"

cp -av "$PLAY_PY" "$BK/play.py.bak"

python - <<'PY'
from pathlib import Path

p = Path("scripts/skrl/play.py")
text = p.read_text()

old = '''def _install_hisaf_transformer_runner_patch():
    """Patch skrl Runner to use HiSAF Transformer shared actor-critic in play.

    Training used HiSAFTransformerSharedModel. Play must construct the same
    model class before loading the checkpoint; otherwise state_dict keys will
    mismatch against the default MLP SharedModel.
    """
    import os

    if os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") != "1":
        print("[HiSAF] Transformer model patch disabled for play")
        return
'''

new = '''def _install_hisaf_transformer_runner_patch():
    """Patch skrl Runner to use the HiSAF registry shared actor-critic in play.

    Training replaces skrl's default MLP SharedModel with a HiSAF registry model
    such as:

        temporal_predictive_transformer
        temporal_predictive_lstm

    Play must construct the same model class before loading the checkpoint;
    otherwise state_dict keys mismatch against the default MLP SharedModel.

    Backward compatibility:
        HISAF_USE_TRANSFORMER_MODEL=1 is no longer required. If HISAF_MODEL_TYPE
        or MODEL_TYPE is set, the registry patch is enabled automatically.
    """
    import os

    model_type = os.environ.get("HISAF_MODEL_TYPE") or os.environ.get("MODEL_TYPE")
    explicit_enable = os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") == "1"
    explicit_disable = os.environ.get("HISAF_DISABLE_REGISTRY_MODEL_PATCH", "0") == "1"

    if explicit_disable:
        print("[HiSAF] HiSAF registry model patch disabled by HISAF_DISABLE_REGISTRY_MODEL_PATCH=1")
        return

    if not model_type and not explicit_enable:
        print("[HiSAF] HiSAF registry model patch disabled for play: HISAF_MODEL_TYPE/MODEL_TYPE not set")
        return

    if model_type:
        os.environ["HISAF_MODEL_TYPE"] = model_type
    else:
        os.environ.setdefault("HISAF_MODEL_TYPE", "temporal_predictive_transformer")
'''

if old not in text:
    raise RuntimeError("Could not find old _install_hisaf_transformer_runner_patch header/block")

text = text.replace(old, new)

text = text.replace(
    '    print("[HiSAF] Installed Transformer Runner model patch for play")',
    '    print("[HiSAF] Installed HiSAF registry Runner model patch for play")',
)

text = text.replace(
    '        model_type = os.environ.get("HISAF_MODEL_TYPE", "gru")',
    '        model_type = os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "temporal_predictive_lstm"))',
)

p.write_text(text)
print("[OK] play.py registry model patch enabled for LSTM/Transformer")
PY

python -m py_compile "$PLAY_PY"

echo
echo "===== verify patch lines ====="
grep -n \
  "def _install_hisaf_transformer_runner_patch\\|HiSAF registry\\|HISAF_MODEL_TYPE\\|MODEL_TYPE\\|HISAF_DISABLE_REGISTRY_MODEL_PATCH\\|Installed HiSAF registry" \
  "$PLAY_PY" | head -n 120

echo
echo "[OK] play.py patched"
echo "Backup: $BK/play.py.bak"
