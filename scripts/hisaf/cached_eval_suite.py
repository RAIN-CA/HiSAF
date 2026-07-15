from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path("/root/autodl-tmp/workspace/HiSAF")


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha1_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(value, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def metric(row: dict[str, str], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if row.get(key, "") not in ("", None):
            return fnum(row.get(key), default)
    return default


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def pct(x: float) -> str:
    return f"{100.0 * float(x):.2f}%"


def pp(x: float) -> str:
    return f"{100.0 * float(x):+.2f}"


def load_registry(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"[ERROR] empty registry: {path}")
    return {row["label"]: row for row in rows}


def parse_eval_log_for_path(log_path: Path, key: str) -> Path | None:
    if not log_path.exists():
        return None
    prefix = f"{key}="
    for line in reversed(log_path.read_text(errors="ignore").splitlines()):
        if line.startswith(prefix):
            value = line.split("=", 1)[1].strip()
            if value:
                p = Path(value)
                if not p.is_absolute():
                    p = ROOT / p
                return p
    return None


def run_one_eval(
    *,
    label: str,
    model: dict[str, str],
    round_idx: int,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, str]:
    ckpt = ROOT / model["checkpoint"]
    train_config = ROOT / model["train_config"]
    row_model_type = (model.get("model_type", "") or "").strip()

    if not ckpt.exists():
        raise SystemExit(f"[ERROR] checkpoint not found for {label}: {ckpt}")
    if not train_config.exists():
        raise SystemExit(f"[ERROR] train_config not found for {label}: {train_config}")

    ckpt_stat = ckpt.stat()
    payload = {
        "label": label,
        "checkpoint_abs": str(ckpt.resolve()),
        "checkpoint_size": ckpt_stat.st_size,
        "checkpoint_mtime_ns": ckpt_stat.st_mtime_ns,
        "train_config_abs": str(train_config.resolve()),
        "train_config_sha1": sha1_file(train_config),
        "task": args.task,
        "model_type": row_model_type or args.model_type,
        "scenarios": args.scenarios,
        "num_envs": args.num_envs,
        "eval_steps": args.steps,
        "action_hold": args.action_hold,
        "success_road_tolerance_m": args.success_road_tolerance_m,
        "success_multi_dynamic_road_tolerance_m": args.success_multi_dynamic_road_tolerance_m,
        "success_ignore_out_of_road": args.success_ignore_out_of_road,
        "hard_road_tolerance_m": args.hard_road_tolerance_m,
        "multi_dynamic_hard_road_tolerance_m": args.multi_dynamic_hard_road_tolerance_m,
        "multi_dynamic_ignore_out_of_road_termination": args.multi_dynamic_ignore_out_of_road_termination,
        "multi_dynamic_ignore_out_of_road_reward": args.multi_dynamic_ignore_out_of_road_reward,
        "seed": seed,
    }

    cache_key = sha1_text(json.dumps(payload, sort_keys=True))[:16]
    record_dir = ROOT / args.record_root / label / cache_key
    eval_dir = record_dir / "eval"
    metadata_json = record_dir / "metadata.json"
    log_path = record_dir / "eval.log"
    final_csv = record_dir / "eval_summary.csv"
    final_report = record_dir / "eval_report.md"

    cache_hit = False
    if not args.force and metadata_json.exists() and final_csv.exists() and final_report.exists():
        try:
            meta = json.loads(metadata_json.read_text())
            cache_hit = meta.get("payload") == payload and meta.get("status") == "complete"
        except Exception:
            cache_hit = False

    if cache_hit:
        print(f"[HiSAF][EvalSuite] cache hit: label={label} round={round_idx} seed={seed} record={record_dir}", flush=True)
        status = "hit"
    else:
        print(f"[HiSAF][EvalSuite] cache miss: label={label} round={round_idx} seed={seed}", flush=True)
        record_dir.mkdir(parents=True, exist_ok=True)
        eval_dir.mkdir(parents=True, exist_ok=True)

        metadata_json.write_text(json.dumps({
            "status": "running",
            "payload": payload,
            "description": model.get("description", ""),
        }, indent=2, ensure_ascii=False) + "\n")

        env = os.environ.copy()

        # Evaluation must use each checkpoint's own config.
        # Clear inherited HiSAF/model variables first because export_experiment_config.py
        # emits ${VAR:-value}; stale parent values would otherwise override the YAML.
        for key in (
            "MODEL_TYPE",
            "HISAF_MODEL_TYPE",
            "HISAF_EXPERIMENT_CONFIG",
            "HISAF_MODEL_HISTORY_LEN",
            "HISAF_RADAR_BEV_HISTORY_LEN",
            "HISAF_MODEL_FUTURE_STEPS",
            "HISAF_MODEL_D_MODEL",
            "HISAF_MODEL_NHEAD",
            "HISAF_MODEL_GOAL_EMBED_DIM",
            "HISAF_MODEL_HEAD_HIDDEN_DIM",
            "HISAF_MODEL_VELOCITY_DIM",
            "HISAF_MODEL_VELOCITY_FUSION",
            "HISAF_MODEL_USE_VELOCITY_TOKEN",
            "HISAF_MODEL_USE_TIME_EMBEDDING",
            "HISAF_MODEL_USE_FUTURE_ROLLOUT",
            "HISAF_MODEL_USE_TRANSFORMER_DECODER",
            "HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER",
            "CHECKPOINT",
            "HISAF_CHECKPOINT",
        ):
            env.pop(key, None)

        env.update({
            "TASK": args.task,
            "EXPERIMENT_CONFIG": str(train_config),
            "HISAF_EXPERIMENT_CONFIG": str(train_config),
            "CHECKPOINT": str(ckpt),
            "HISAF_CHECKPOINT": str(ckpt),
            "NUM_ENVS": str(args.num_envs),
            "EVAL_STEPS": str(args.steps),
            "ACTION_HOLD": str(args.action_hold),
            "SCENARIOS": args.scenarios,
            "SEED": str(seed),
            "OUT_ROOT": str(eval_dir),
            "HISAF_EVAL_OUT_ROOT": str(eval_dir),
            "SUCCESS_ROAD_TOLERANCE_M": str(args.success_road_tolerance_m),
            "SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M": str(args.success_multi_dynamic_road_tolerance_m),
            "SUCCESS_IGNORE_OUT_OF_ROAD": str(args.success_ignore_out_of_road),
            "HARD_ROAD_TOLERANCE_M": str(args.hard_road_tolerance_m),
            "MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M": str(args.multi_dynamic_hard_road_tolerance_m),
            "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION": str(args.multi_dynamic_ignore_out_of_road_termination),
            "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD": str(args.multi_dynamic_ignore_out_of_road_reward),
        })

        if row_model_type:
            env["MODEL_TYPE"] = row_model_type
            env["HISAF_MODEL_TYPE"] = row_model_type
        else:
            env["MODEL_TYPE"] = args.model_type
            env["HISAF_MODEL_TYPE"] = args.model_type

        with log_path.open("w") as log_f:
            proc = subprocess.run(
                ["bash", "eval.sh"],
                cwd=ROOT,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )

        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-120:])
            metadata_json.write_text(json.dumps({
                "status": "failed",
                "payload": payload,
                "log_path": str(log_path),
            }, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"[ERROR] eval failed for {label} round={round_idx}. Log: {log_path}\n{tail}")

        generated_csv = eval_dir / "eval_summary.csv"
        generated_report = eval_dir / "eval_report.md"

        if not generated_csv.exists():
            generated_csv = parse_eval_log_for_path(log_path, "CSV")
        if not generated_report.exists():
            generated_report = parse_eval_log_for_path(log_path, "REPORT")

        if generated_csv is None or not generated_csv.exists():
            raise SystemExit(f"[ERROR] could not find eval CSV for {label}. Log: {log_path}")
        if generated_report is None or not generated_report.exists():
            raise SystemExit(f"[ERROR] could not find eval report for {label}. Log: {log_path}")

        if generated_csv.resolve() != final_csv.resolve():
            shutil.copy2(generated_csv, final_csv)
        if generated_report.resolve() != final_report.resolve():
            shutil.copy2(generated_report, final_report)

        metadata_json.write_text(json.dumps({
            "status": "complete",
            "payload": payload,
            "description": model.get("description", ""),
            "eval_summary_csv": str(final_csv),
            "eval_report_md": str(final_report),
            "log_path": str(log_path),
            "generated_csv": str(generated_csv),
            "generated_report": str(generated_report),
        }, indent=2, ensure_ascii=False) + "\n")
        status = "miss_ran"

    return {
        "label": label,
        "round": str(round_idx),
        "seed": str(seed),
        "cache_status": status,
        "checkpoint": model["checkpoint"],
        "train_config": model["train_config"],
        "record_dir": str(record_dir),
        "eval_csv": str(final_csv),
        "eval_report": str(final_report),
        "metadata_json": str(metadata_json),
        "log_path": str(log_path),
    }


def aggregate_suite(suite_root: Path, baseline_label: str) -> None:
    manifest = suite_root / "eval_suite_manifest.csv"
    raw_csv = suite_root / "raw_eval_results.csv"
    summary_csv = suite_root / "per_scenario_summary.csv"
    agg_csv = suite_root / "aggregate_summary.csv"
    report_md = suite_root / "comparison_report.md"

    records: list[dict[str, str]] = []

    with manifest.open(newline="") as f:
        for run in csv.DictReader(f):
            with Path(run["eval_csv"]).open(newline="") as g:
                for row in csv.DictReader(g):
                    rec = dict(row)
                    rec.update({
                        "label": run["label"],
                        "round": run["round"],
                        "seed": run["seed"],
                        "cache_status": run["cache_status"],
                        "checkpoint": run["checkpoint"],
                        "train_config": run["train_config"],
                        "record_dir": run["record_dir"],
                        "source_csv": run["eval_csv"],
                        "source_log": run["log_path"],
                    })
                    records.append(rec)

    if not records:
        raise SystemExit("[ERROR] no eval records found")

    preferred = [
        "label", "round", "seed", "cache_status", "action_hold", "scenario", "reward_mean",
        "done_count", "success_count", "success_rate_per_done",
        "goal_reach_success_count", "goal_reach_success_rate_per_done",
        "road_offset_ratio_done_mean",
        "road_offset_gt_5pct_count", "road_offset_gt_5pct_rate_per_done",
        "road_offset_gt_10pct_count", "road_offset_gt_10pct_rate_per_done",
        "road_offset_gt_15pct_count", "road_offset_gt_15pct_rate_per_done",
        "collision_count", "collision_rate_per_done",
        "out_of_road_count", "out_of_road_rate_per_done",
        "termination_out_of_road_count", "termination_out_of_road_rate_per_done",
        "success_out_of_road_count", "success_out_of_road_rate_per_done",
        "fall_count", "fall_rate_per_done",
        "timeout_count", "timeout_rate_per_done",
        "checkpoint", "train_config", "record_dir", "source_csv", "source_log",
    ]
    all_fields = list(preferred)
    for rec in records:
        for key in rec:
            if key not in all_fields:
                all_fields.append(key)

    with raw_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    by_label_scenario: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for rec in records:
        by_label_scenario[(rec["label"], str(rec["scenario"]))].append(rec)

    summary_rows = []
    for (label, scenario), rows in sorted(by_label_scenario.items(), key=lambda kv: (int(float(kv[0][1])), kv[0][0])):
        success = [metric(r, "success_rate_per_done", "success_rate") for r in rows]
        goal_reach_success = [metric(r, "goal_reach_success_rate_per_done") for r in rows]
        road_offset_ratio = [metric(r, "road_offset_ratio_done_mean") for r in rows]
        road_offset_gt5 = [metric(r, "road_offset_gt_5pct_rate_per_done") for r in rows]
        road_offset_gt10 = [metric(r, "road_offset_gt_10pct_rate_per_done") for r in rows]
        road_offset_gt15 = [metric(r, "road_offset_gt_15pct_rate_per_done") for r in rows]
        collision = [metric(r, "collision_rate_per_done", "collision_rate") for r in rows]
        outroad = [metric(r, "out_of_road_rate_per_done", "out_of_road_rate") for r in rows]
        termination_outroad = [
            metric(r, "termination_out_of_road_rate_per_done", "termination_out_of_road_rate")
            for r in rows
        ]
        success_outroad = [
            metric(r, "success_out_of_road_rate_per_done", "success_out_of_road_rate")
            for r in rows
        ]
        fall = [metric(r, "fall_rate_per_done", "fall_rate") for r in rows]
        timeout = [metric(r, "timeout_rate_per_done", "timeout_rate") for r in rows]
        reward = [metric(r, "reward_mean") for r in rows]
        done = [metric(r, "done_count", "done") for r in rows]

        summary_rows.append({
            "label": label,
            "scenario": scenario,
            "rounds": len(rows),
            "success_rate_mean": mean(success),
            "success_rate_std": std(success),
            "goal_reach_success_rate_mean": mean(goal_reach_success),
            "goal_reach_success_rate_std": std(goal_reach_success),
            "goal_reach_success_rate_per_done": mean(goal_reach_success),
            "road_offset_ratio_done_mean": mean(road_offset_ratio),
            "road_offset_ratio_done_std": std(road_offset_ratio),
            "road_offset_gt_5pct_rate_mean": mean(road_offset_gt5),
            "road_offset_gt_5pct_rate_std": std(road_offset_gt5),
            "road_offset_gt_5pct_rate_per_done": mean(road_offset_gt5),
            "road_offset_gt_10pct_rate_mean": mean(road_offset_gt10),
            "road_offset_gt_10pct_rate_std": std(road_offset_gt10),
            "road_offset_gt_10pct_rate_per_done": mean(road_offset_gt10),
            "road_offset_gt_15pct_rate_mean": mean(road_offset_gt15),
            "road_offset_gt_15pct_rate_std": std(road_offset_gt15),
            "road_offset_gt_15pct_rate_per_done": mean(road_offset_gt15),
            "collision_rate_mean": mean(collision),
            "collision_rate_std": std(collision),
            "out_of_road_rate_mean": mean(outroad),
            "out_of_road_rate_std": std(outroad),
            "termination_out_of_road_rate_mean": mean(termination_outroad),
            "termination_out_of_road_rate_std": std(termination_outroad),
            "termination_out_of_road_rate_per_done": mean(termination_outroad),
            "success_out_of_road_rate_mean": mean(success_outroad),
            "success_out_of_road_rate_std": std(success_outroad),
            "fall_rate_mean": mean(fall),
            "fall_rate_std": std(fall),
            "timeout_rate_mean": mean(timeout),
            "timeout_rate_std": std(timeout),
            "reward_mean": mean(reward),
            "reward_std": std(reward),
            "done_mean": mean(done),
        })

    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        by_label[str(row["label"])].append(row)

    agg_rows = []
    for label, rows in sorted(by_label.items()):
        agg_rows.append({
            "label": label,
            "num_scenarios": len(rows),
            "mean_success_across_scenarios": mean([float(r["success_rate_mean"]) for r in rows]),
            "mean_goal_reach_success_across_scenarios": mean([float(r.get("goal_reach_success_rate_mean", 0.0)) for r in rows]),
            "goal_reach_success_rate_per_done": mean([float(r.get("goal_reach_success_rate_per_done", r.get("goal_reach_success_rate_mean", 0.0))) for r in rows]),
            "mean_road_offset_ratio_done_across_scenarios": mean([float(r.get("road_offset_ratio_done_mean", 0.0)) for r in rows]),
            "road_offset_ratio_done_mean": mean([float(r.get("road_offset_ratio_done_mean", 0.0)) for r in rows]),
            "mean_road_offset_gt_5pct_across_scenarios": mean([float(r.get("road_offset_gt_5pct_rate_mean", 0.0)) for r in rows]),
            "road_offset_gt_5pct_rate_per_done": mean([float(r.get("road_offset_gt_5pct_rate_per_done", r.get("road_offset_gt_5pct_rate_mean", 0.0))) for r in rows]),
            "mean_road_offset_gt_10pct_across_scenarios": mean([float(r.get("road_offset_gt_10pct_rate_mean", 0.0)) for r in rows]),
            "road_offset_gt_10pct_rate_per_done": mean([float(r.get("road_offset_gt_10pct_rate_per_done", r.get("road_offset_gt_10pct_rate_mean", 0.0))) for r in rows]),
            "mean_road_offset_gt_15pct_across_scenarios": mean([float(r.get("road_offset_gt_15pct_rate_mean", 0.0)) for r in rows]),
            "road_offset_gt_15pct_rate_per_done": mean([float(r.get("road_offset_gt_15pct_rate_per_done", r.get("road_offset_gt_15pct_rate_mean", 0.0))) for r in rows]),
            "mean_collision_across_scenarios": mean([float(r["collision_rate_mean"]) for r in rows]),
            "mean_out_of_road_across_scenarios": mean([float(r["out_of_road_rate_mean"]) for r in rows]),
            "mean_termination_out_of_road_across_scenarios": mean([
                float(r.get("termination_out_of_road_rate_mean", 0.0)) for r in rows
            ]),
            "termination_out_of_road_rate_per_done": mean([
                float(r.get("termination_out_of_road_rate_per_done", r.get("termination_out_of_road_rate_mean", 0.0))) for r in rows
            ]),
            "mean_success_out_of_road_across_scenarios": mean([
                float(r.get("success_out_of_road_rate_mean", 0.0)) for r in rows
            ]),
            "mean_fall_across_scenarios": mean([float(r["fall_rate_mean"]) for r in rows]),
            "mean_reward_across_scenarios": mean([float(r["reward_mean"]) for r in rows]),
        })

    with agg_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)

    labels = sorted(by_label.keys())
    scenarios = sorted({str(r["scenario"]) for r in summary_rows}, key=lambda x: int(float(x)))
    summary_by_key = {(r["label"], str(r["scenario"])): r for r in summary_rows}
    agg_by_label = {r["label"]: r for r in agg_rows}

    lines = []
    lines.append("# HiSAF Cached Evaluation Suite Report")
    lines.append("")
    lines.append("## Run configuration")
    lines.append("")
    run_config = suite_root / "run_config.txt"
    if run_config.exists():
        for line in run_config.read_text().splitlines():
            lines.append(f"- `{line}`")

    lines.append("")
    lines.append("## Aggregate comparison")
    lines.append("")
    lines.append("| model | scenarios | mean_success | goal_reach_success | mean_collision | raw_out_of_road | termination_out_of_road | success_out_of_road | offset>5% | offset>10% | offset>15% | mean_fall | mean_reward |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in labels:
        row = agg_by_label[label]
        lines.append(
            f"| {label} | {row['num_scenarios']} | {pct(row['mean_success_across_scenarios'])} | "
            f"{pct(row.get('mean_goal_reach_success_across_scenarios', 0.0))} | "
            f"{pct(row['mean_collision_across_scenarios'])} | {pct(row['mean_out_of_road_across_scenarios'])} | "
            f"{pct(row.get('mean_termination_out_of_road_across_scenarios', 0.0))} | "
            f"{pct(row.get('mean_success_out_of_road_across_scenarios', 0.0))} | "
            f"{pct(row.get('mean_road_offset_gt_5pct_across_scenarios', 0.0))} | "
            f"{pct(row.get('mean_road_offset_gt_10pct_across_scenarios', 0.0))} | "
            f"{pct(row.get('mean_road_offset_gt_15pct_across_scenarios', 0.0))} | "
            f"{pct(row['mean_fall_across_scenarios'])} | {float(row['mean_reward_across_scenarios']):.6f} |"
        )

    if baseline_label in agg_by_label:
        base = agg_by_label[baseline_label]
        lines.append("")
        lines.append(f"## Delta vs `{baseline_label}`")
        lines.append("")
        lines.append("| model | success_delta_pp | collision_delta_pp | out_of_road_delta_pp | reward_delta |")
        lines.append("|---|---:|---:|---:|---:|")
        for label in labels:
            if label == baseline_label:
                continue
            row = agg_by_label[label]
            lines.append(
                f"| {label} | "
                f"{pp(float(row['mean_success_across_scenarios']) - float(base['mean_success_across_scenarios']))} | "
                f"{pp(float(row['mean_collision_across_scenarios']) - float(base['mean_collision_across_scenarios']))} | "
                f"{pp(float(row['mean_out_of_road_across_scenarios']) - float(base['mean_out_of_road_across_scenarios']))} | "
                f"{float(row['mean_reward_across_scenarios']) - float(base['mean_reward_across_scenarios']):+.6f} |"
            )

    lines.append("")
    lines.append("## Per-scenario success")
    lines.append("")
    lines.append("| scenario | " + " | ".join(f"{label}" for label in labels) + " |")
    lines.append("|---:|" + "|".join(["---:"] * len(labels)) + "|")
    for scenario in scenarios:
        vals = []
        for label in labels:
            row = summary_by_key.get((label, scenario))
            vals.append(pct(row["success_rate_mean"]) if row else "NA")
        lines.append(f"| {scenario} | " + " | ".join(vals) + " |")

    lines.append("")
    lines.append("## Per-scenario collision")
    lines.append("")
    lines.append("| scenario | " + " | ".join(f"{label}" for label in labels) + " |")
    lines.append("|---:|" + "|".join(["---:"] * len(labels)) + "|")
    for scenario in scenarios:
        vals = []
        for label in labels:
            row = summary_by_key.get((label, scenario))
            vals.append(pct(row["collision_rate_mean"]) if row else "NA")
        lines.append(f"| {scenario} | " + " | ".join(vals) + " |")

    lines.append("")
    lines.append("## Data files")
    lines.append("")
    lines.append(f"- Manifest: `{manifest}`")
    lines.append(f"- Raw results: `{raw_csv}`")
    lines.append(f"- Per-scenario summary: `{summary_csv}`")
    lines.append(f"- Aggregate summary: `{agg_csv}`")

    report_md.write_text("\n".join(lines) + "\n")

    print("============================================================")
    print("[HiSAF][EvalSuite] Aggregation complete")
    print(f"SUITE_ROOT={suite_root}")
    print(f"MANIFEST={manifest}")
    print(f"RAW_CSV={raw_csv}")
    print(f"SUMMARY_CSV={summary_csv}")
    print(f"AGG_CSV={agg_csv}")
    print(f"REPORT={report_md}")
    print("============================================================")
    print(report_md.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="configs/eval/stageb_model_registry.csv")
    parser.add_argument("--labels", default="final8000,stageB_flexible_x4")
    parser.add_argument("--baseline-label", default="final8000")
    parser.add_argument("--task", default="Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0")
    parser.add_argument("--model-type", default="temporal_predictive_lstm_vel_token")
    parser.add_argument("--scenarios", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--action-hold", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--success-road-tolerance-m", default="0.0")
    parser.add_argument("--success-multi-dynamic-road-tolerance-m", default="0.0")
    parser.add_argument("--success-ignore-out-of-road", default="0")
    parser.add_argument("--hard-road-tolerance-m", default="0.0")
    parser.add_argument("--multi-dynamic-hard-road-tolerance-m", default="0.0")
    parser.add_argument("--multi-dynamic-ignore-out-of-road-termination", default="0")
    parser.add_argument("--multi-dynamic-ignore-out-of-road-reward", default="0")
    parser.add_argument("--record-root", default="outputs/eval_records")
    parser.add_argument("--suite-root", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    registry = load_registry(ROOT / args.registry)
    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    if not labels:
        raise SystemExit("[ERROR] no model labels provided")
    for label in labels:
        if label not in registry:
            raise SystemExit(f"[ERROR] label not found in registry: {label}")

    if args.suite_root:
        suite_root = ROOT / args.suite_root
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suite_root = ROOT / "outputs" / "eval_suites" / f"suite_{stamp}"
    suite_root.mkdir(parents=True, exist_ok=True)

    run_config = {
        "labels": ",".join(labels),
        "baseline_label": args.baseline_label,
        "task": args.task,
        "model_type": args.model_type,
        "scenarios": args.scenarios,
        "num_envs": args.num_envs,
        "steps": args.steps,
        "action_hold": args.action_hold,
        "rounds": args.rounds,
        "success_road_tolerance_m": args.success_road_tolerance_m,
        "success_multi_dynamic_road_tolerance_m": args.success_multi_dynamic_road_tolerance_m,
        "success_ignore_out_of_road": args.success_ignore_out_of_road,
        "hard_road_tolerance_m": args.hard_road_tolerance_m,
        "multi_dynamic_hard_road_tolerance_m": args.multi_dynamic_hard_road_tolerance_m,
        "multi_dynamic_ignore_out_of_road_termination": args.multi_dynamic_ignore_out_of_road_termination,
        "multi_dynamic_ignore_out_of_road_reward": args.multi_dynamic_ignore_out_of_road_reward,
        "seed_base": args.seed_base,
        "registry": args.registry,
        "record_root": args.record_root,
        "suite_root": str(suite_root),
        "force": args.force,
    }
    (suite_root / "run_config.txt").write_text(
        "\n".join(f"{k}={v}" for k, v in run_config.items()) + "\n"
    )

    print("============================================================")
    print("[HiSAF] Cached checkpoint eval suite")
    print("============================================================")
    for k, v in run_config.items():
        print(f"{k}={v}")
    print("============================================================")

    manifest_rows = []
    for label in labels:
        for round_idx in range(1, args.rounds + 1):
            seed = args.seed_base + round_idx - 1
            manifest_rows.append(run_one_eval(
                label=label,
                model=registry[label],
                round_idx=round_idx,
                seed=seed,
                args=args,
            ))

    manifest = suite_root / "eval_suite_manifest.csv"
    fields = list(manifest_rows[0].keys())
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    aggregate_suite(suite_root, args.baseline_label)


if __name__ == "__main__":
    main()
