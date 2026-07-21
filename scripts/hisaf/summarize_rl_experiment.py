#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(cwd) if cwd else None, stderr=subprocess.STDOUT, text=True)
    except Exception as exc:
        return f"[command failed] {' '.join(cmd)}\n{exc}\n"


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def extract_scalars(run_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "run_dir": str(run_dir),
        "event_files": [],
        "tags": [],
        "latest": {},
        "best": {},
        "notes": [],
    }

    event_files = sorted(run_dir.rglob("events.out.tfevents.*"))
    result["event_files"] = [str(p) for p in event_files]

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:
        result["notes"].append(f"EventAccumulator unavailable: {exc}")
        return result

    all_rows: list[dict] = []
    tag_values: dict[str, list[tuple[int, float]]] = {}

    for event_file in event_files:
        try:
            acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
            acc.Reload()
            tags = acc.Tags().get("scalars", [])
            for tag in tags:
                result["tags"].append(tag)
                for e in acc.Scalars(tag):
                    row = {
                        "event_file": str(event_file),
                        "tag": tag,
                        "step": int(e.step),
                        "wall_time": float(e.wall_time),
                        "value": float(e.value),
                    }
                    all_rows.append(row)
                    tag_values.setdefault(tag, []).append((int(e.step), float(e.value)))
        except Exception as exc:
            result["notes"].append(f"failed to read {event_file}: {exc}")

    result["tags"] = sorted(set(result["tags"]))

    with (out_dir / "scalars_all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["event_file", "tag", "step", "wall_time", "value"])
        writer.writeheader()
        writer.writerows(all_rows)

    keywords = [
        "reached_goal", "success", "collision", "out_of_road", "outroad",
        "fall", "timeout", "goal_dist", "reward", "return", "loss",
        "entropy", "kl", "episode", "termination", "progress",
    ]

    interesting_tags = []
    for tag in result["tags"]:
        if any(k in tag.lower() for k in keywords):
            interesting_tags.append(tag)

    with (out_dir / "scalars_interesting.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "step", "value"])
        writer.writeheader()
        for tag in sorted(set(interesting_tags)):
            for step, value in sorted(tag_values.get(tag, []), key=lambda x: x[0]):
                writer.writerow({"tag": tag, "step": step, "value": value})

    for tag, values in tag_values.items():
        if not values:
            continue

        values = sorted(values, key=lambda x: x[0])
        latest_step, latest_value = values[-1]
        result["latest"][tag] = {"step": latest_step, "value": latest_value}

        finite = [(s, v) for s, v in values if math.isfinite(v)]
        if finite:
            lower = tag.lower()
            if any(k in lower for k in ["collision", "out_of_road", "outroad", "fall", "timeout", "loss", "goal_dist"]):
                best_step, best_value = min(finite, key=lambda x: x[1])
            else:
                best_step, best_value = max(finite, key=lambda x: x[1])
            result["best"][tag] = {"step": best_step, "value": best_value}

    (out_dir / "tags.txt").write_text("\n".join(result["tags"]) + "\n")
    return result


def write_metric_summary(metrics: dict, out_file: Path):
    tags = metrics.get("tags", [])
    latest = metrics.get("latest", {})
    best = metrics.get("best", {})

    key_order = [
        "episode/reached_goal_rate",
        "episode/collision_rate",
        "episode/out_of_road_rate",
        "episode/fall_rate",
        "episode/timeout_rate",
        "episode/mean_goal_dist_on_done",
    ]

    lines = []
    lines.append("# HiSAF RL Experiment Summary")
    lines.append("")
    lines.append(f"Run dir: `{metrics.get('run_dir', '')}`")
    lines.append(f"Event files: {len(metrics.get('event_files', []))}")
    lines.append("")
    lines.append("## Key metrics")

    used = set()
    for tag in key_order:
        if tag in latest:
            used.add(tag)
            l = latest[tag]
            b = best.get(tag)
            line = f"- {tag}: latest step={l['step']}, value={l['value']:.6g}"
            if b:
                line += f"; best step={b['step']}, value={b['value']:.6g}"
            lines.append(line)

    lines.append("")
    lines.append("## Other relevant metrics")
    for tag in sorted(tags):
        if tag in used:
            continue
        lower = tag.lower()
        if any(k in lower for k in ["reward", "loss", "entropy", "kl", "episode", "collision", "goal", "timeout", "fall", "out"]):
            l = latest.get(tag)
            b = best.get(tag)
            if l:
                line = f"- {tag}: latest step={l['step']}, value={l['value']:.6g}"
                if b:
                    line += f"; best step={b['step']}, value={b['value']:.6g}"
                lines.append(line)

    notes = metrics.get("notes", [])
    if notes:
        lines.append("")
        lines.append("## Notes")
        for note in notes:
            lines.append(f"- {note}")

    out_file.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=str(__import__("hisaf.paths", fromlist=["HISAF_ROOT"]).HISAF_ROOT))
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--model_type", required=True)
    parser.add_argument("--num_envs", required=True)
    parser.add_argument("--iters", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--status", default="unknown")
    parser.add_argument("--log_file", default="")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metadata").mkdir(exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    (out_dir / "tensorboard").mkdir(exist_ok=True)
    (out_dir / "project_state").mkdir(exist_ok=True)
    (out_dir / "code_snapshot").mkdir(exist_ok=True)

    run_info = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": args.status,
        "project_root": str(project_root),
        "run_dir": str(run_dir),
        "suffix": args.suffix,
        "model_type": args.model_type,
        "num_envs": args.num_envs,
        "iters": args.iters,
        "scenarios": args.scenarios,
        "log_file": args.log_file,
        "task": "Isaac-HiSAF-Go2-Avoidance-Direct-v0",
        "training_mode": "mixed_no_stageA",
        "locomotion": "3ms RSL-RL checkpoint",
        "reward_profile": "basic_abs",
    }
    (out_dir / "metadata" / "run_info.json").write_text(json.dumps(run_info, indent=2))
    (out_dir / "metadata" / "environment.txt").write_text(
        "\n".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("HISAF_") or k in ["MODEL_TYPE", "NUM_ENVS", "ITERS", "SCENARIOS", "SUFFIX"])
        + "\n"
    )

    copy_if_exists(run_dir / "params", out_dir / "metadata" / "params")
    copy_if_exists(run_dir / "checkpoints", out_dir / "checkpoints" / "index_source_not_copied")

    if args.log_file:
        copy_if_exists(Path(args.log_file), out_dir / "logs" / Path(args.log_file).name)

    with (out_dir / "checkpoints" / "checkpoint_index.txt").open("w") as f:
        if (run_dir / "checkpoints").exists():
            for path in sorted((run_dir / "checkpoints").glob("*")):
                if path.is_file():
                    f.write(f"{path} | {path.stat().st_size} bytes\n")

    (out_dir / "project_state" / "git_status_short.txt").write_text(run_cmd(["git", "status", "--short"], project_root))
    (out_dir / "project_state" / "git_diff_stat.txt").write_text(run_cmd(["git", "diff", "--stat"], project_root))
    (out_dir / "project_state" / "git_diff.patch").write_text(run_cmd(["git", "diff"], project_root))
    (out_dir / "project_state" / "git_log_oneline.txt").write_text(run_cmd(["git", "log", "--oneline", "-n", "80"], project_root))

    focused_files = [
        "source/hisaf/hisaf/learning/models/temporal_predictive_transformer.py",
        "source/hisaf/hisaf/learning/models/registry.py",
        "source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_env.py",
        "source/hisaf/hisaf/tasks/direct/go2_avoidance/go2_avoidance_basic_reward.py",
        "source/hisaf/hisaf/locomotion/go2_locomotion_adapter.py",
        "train_predictive_mixed_no_stageA.sh",
        "play.sh",
        "scripts/skrl/train.py",
        "scripts/skrl/play.py",
    ]
    for rel in focused_files:
        src = project_root / rel
        if src.exists():
            dst = out_dir / "code_snapshot" / rel
            copy_if_exists(src, dst)

    metrics = extract_scalars(run_dir, out_dir / "tensorboard")
    (out_dir / "summary_metrics.json").write_text(json.dumps(metrics, indent=2))
    write_metric_summary(metrics, out_dir / "summary_metrics.md")

    if args.archive:
        archive_path = out_dir.with_suffix(".tar.gz")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(out_dir, arcname=out_dir.name)
        print(f"[OK] archive={archive_path}")

    print(f"[OK] summary_dir={out_dir}")
    print(f"[OK] metrics_md={out_dir / 'summary_metrics.md'}")


if __name__ == "__main__":
    main()
