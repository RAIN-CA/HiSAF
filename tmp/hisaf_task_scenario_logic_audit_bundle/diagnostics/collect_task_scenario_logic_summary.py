from pathlib import Path
import re
import ast
import subprocess
import datetime

HISAF_ROOT = Path("/home/dion/workplace/HiSAF/hisaf")
BUNDLE = Path("/home/dion/workplace/HiSAF/hisaf/tmp/hisaf_task_scenario_logic_audit_bundle")
OUT = BUNDLE / "TASK_SCENARIO_LOGIC_AUDIT_SUMMARY.log"

FILES = {
    "env": HISAF_ROOT / "source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py",
    "model": HISAF_ROOT / "source/hisaf/hisaf/learning/hisaf_transformer_model.py",
    "loco_adapter": HISAF_ROOT / "source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py",
    "train": HISAF_ROOT / "scripts/skrl/train.py",
    "play": HISAF_ROOT / "scripts/skrl/play.py",
    "play_sh": HISAF_ROOT / "scripts/hisaf/play.sh",
    "play_hisaf": HISAF_ROOT / "scripts/hisaf/play_hisaf_go2_avoidance.sh",
    "train_headless": HISAF_ROOT / "scripts/hisaf/train_hisaf_go2_avoidance_headless.sh",
    "cfg": HISAF_ROOT / "source/hisaf/hisaf/tasks/direct/go2_avoidance/agents/skrl_ppo_cfg.yaml",
}

def read(path):
    return path.read_text(errors="replace") if path.exists() else ""

def run(cmd, cwd=HISAF_ROOT, timeout=120):
    try:
        return subprocess.check_output(cmd, shell=True, cwd=str(cwd), stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except Exception as e:
        return "[FAILED] " + cmd + "\n" + repr(e) + "\n"

env_text = read(FILES["env"])

def get_method(text, name):
    m = re.search(
        r"    def " + re.escape(name) + r"\(self.*?\):\n.*?(?=\n    def |\nclass |\Z)",
        text,
        flags=re.S,
    )
    return m.group(0) if m else "<METHOD NOT FOUND>"

def grep_lines(text, patterns):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if any(p in line for p in patterns):
            out.append(f"{i}: {line}")
    return "\n".join(out)

def ast_attrs(class_name, attrs):
    result = []
    try:
        tree = ast.parse(env_text)
        cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
        if cls is None:
            return ["<class not found>"]
        for a in attrs:
            val = "<NOT FOUND>"
            for stmt in cls.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and t.id == a:
                            try:
                                val = repr(ast.literal_eval(stmt.value))
                            except Exception:
                                try:
                                    val = ast.unparse(stmt.value)
                                except Exception:
                                    val = "<unparse failed>"
            result.append(f"{a} = {val}")
    except Exception as e:
        result.append(f"<AST ERROR {e}>")
    return result

lines = []
lines.append("HiSAF Task / Scenario Logic Audit Summary")
lines.append("Generated: " + datetime.datetime.now().isoformat(timespec="seconds"))
lines.append("=" * 120)

lines.append("\n1. Key config attrs")
lines.append("=" * 120)
attrs = [
    "observation_space",
    "action_space",
    "episode_length_s",
    "decimation",
    "goal_x",
    "road_width",
    "reached_goal_radius",
    "goal_stop_radius",
    "base_command_vx",
    "max_command_vx",
    "max_command_wz",
    "command_smoothing_alpha",
    "enabled_scenarios",
    "force_scenario",
    "obstacle_radius",
    "obstacle_speed",
    "obstacle_y_min",
    "obstacle_y_max",
    "obstacle_x",
    "dynamic_obstacle_speed",
    "dynamic_obstacle_y_min",
    "dynamic_obstacle_y_max",
    "scenario_sampling_weights",
    "reward_progress_weight",
    "reward_goal_distance_delta_weight",
    "reward_goal_distance_weight",
    "reward_reached_goal_weight",
    "reward_goal_stop_weight",
    "reward_stop_penalty",
    "reward_dynamic_stop_weight",
    "reward_collision_weight",
    "reward_proximity_weight",
    "reward_too_close_weight",
]
lines.extend(ast_attrs("Go2AvoidanceEnvCfg", attrs))

lines.append("\n2. Scenario / obstacle / reset methods")
lines.append("=" * 120)
for name in [
    "_reset_idx",
    "_sample_scenarios",
    "_setup_scenario",
    "_reset_obstacle",
    "_update_dynamic_obstacles",
    "_sync_obstacle_to_sim",
    "_build_radar_bev_observation",
    "_build_radar_bev_multimesh_observation",
    "_get_observations",
]:
    lines.append("\n" + "-" * 120)
    lines.append(name)
    lines.append("-" * 120)
    lines.append(get_method(env_text, name))

lines.append("\n3. Reward / action / done methods")
lines.append("=" * 120)
for name in [
    "_select_command_from_action",
    "_compute_locomotion_command",
    "_pre_physics_step",
    "_apply_action",
    "_get_rewards",
    "_get_dones",
]:
    lines.append("\n" + "-" * 120)
    lines.append(name)
    lines.append("-" * 120)
    lines.append(get_method(env_text, name))

lines.append("\n4. Temporal BEV methods")
lines.append("=" * 120)
for name in [
    "_reset_radar_bev_history",
    "_update_radar_bev_history",
    "_get_radar_bev_history_flat",
    "_build_waypoint_observation",
]:
    lines.append("\n" + "-" * 120)
    lines.append(name)
    lines.append("-" * 120)
    lines.append(get_method(env_text, name))

lines.append("\n5. Transformer model")
lines.append("=" * 120)
lines.append(read(FILES["model"]))

lines.append("\n6. Locomotion adapter")
lines.append("=" * 120)
lines.append(read(FILES["loco_adapter"]))

lines.append("\n7. train/play/scripts key lines")
lines.append("=" * 120)
for label in ["train", "play", "play_sh", "play_hisaf", "train_headless"]:
    txt = read(FILES[label])
    lines.append(f"\n--- {label}: {FILES[label]} ---")
    lines.append(grep_lines(txt, [
        "Runner(",
        "HiSAFTransformer",
        "HISAF_USE_TRANSFORMER",
        "CHECKPOINT",
        "checkpoint",
        "agent.load",
        "force_scenario",
        "SCENARIO",
        "HEADLESS",
        "NUM_ENVS",
        "MAX_ITERATIONS",
        "max_iterations",
        "timesteps",
    ]))

lines.append("\n8. Config YAML")
lines.append("=" * 120)
lines.append(read(FILES["cfg"]))

lines.append("\n9. Grep scenario/dynamic/reward/task terms")
lines.append("=" * 120)
lines.append(run(
    "grep -RIn \"scenario\\|dynamic\\|obstacle\\|direction\\|reverse\\|bounce\\|return\\|speed\\|goal\\|stop\\|reward\\|collision\\|proximity\\|sample\\|random\" "
    "source/hisaf scripts 2>/dev/null | head -n 1600 || true"
))

lines.append("\n10. Py compile")
lines.append("=" * 120)
lines.append(run(
    "python -m py_compile "
    "source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py "
    "source/hisaf/hisaf/learning/hisaf_transformer_model.py "
    "source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py "
    "scripts/skrl/train.py scripts/skrl/play.py"
))

lines.append("\n11. Latest checkpoints")
lines.append("=" * 120)
lines.append(run(
    "find logs/skrl/hisaf_go2_avoidance_direct -type f \\( -name '*.pt' -o -name '*.pth' \\) "
    "-printf '%T@ %p | %s bytes\\n' 2>/dev/null | sort -nr | head -n 100"
))

OUT.write_text("\n".join(lines), errors="replace")
print("[OK] wrote", OUT)
