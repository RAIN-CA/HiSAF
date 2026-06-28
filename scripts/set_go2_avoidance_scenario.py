from pathlib import Path
import sys
import re

SCENARIOS = {
    "random": -1,
    "all": -1,
    "baseline": 0,
    "static_center": 1,
    "static_offset": 2,
    "dynamic_crossing": 3,
}

if len(sys.argv) != 2 or sys.argv[1] not in SCENARIOS:
    print("Usage:")
    print("  python scripts/set_go2_avoidance_scenario.py baseline")
    print("  python scripts/set_go2_avoidance_scenario.py static_center")
    print("  python scripts/set_go2_avoidance_scenario.py static_offset")
    print("  python scripts/set_go2_avoidance_scenario.py dynamic_crossing")
    print("  python scripts/set_go2_avoidance_scenario.py random")
    sys.exit(1)

name = sys.argv[1]
value = SCENARIOS[name]

path = Path("source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py")
text = path.read_text()

if "force_scenario =" not in text:
    raise RuntimeError("force_scenario is not found. Please apply the env patch first.")

text = re.sub(
    r"force_scenario\s*=\s*-?\d+",
    f"force_scenario = {value}",
    text,
)

path.write_text(text)
print(f"[OK] force_scenario set to {value}: {name}")
