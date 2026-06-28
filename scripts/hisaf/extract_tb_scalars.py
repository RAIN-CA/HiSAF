from pathlib import Path
import argparse
import csv
import json
import sys

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except Exception as e:
    print(f"[ERROR] tensorboard import failed: {e}", file=sys.stderr)
    raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        print(f"[WARN] no tensorboard event files in {run_dir}")
        return

    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()

    tags = acc.Tags().get("scalars", [])
    (out_dir / "scalar_tags.json").write_text(json.dumps(tags, indent=2), errors="replace")

    all_rows = []
    final_rows = []

    for tag in tags:
        safe = tag.replace("/", "__").replace(" ", "_").replace(":", "_")
        rows = acc.Scalars(tag)

        with (out_dir / f"{safe}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tag", "wall_time", "step", "value"])
            for e in rows:
                writer.writerow([tag, e.wall_time, e.step, e.value])
                all_rows.append([tag, e.wall_time, e.step, e.value])

        if rows:
            e = rows[-1]
            final_rows.append([tag, e.step, e.value])

    with (out_dir / "all_scalars_long.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "wall_time", "step", "value"])
        writer.writerows(all_rows)

    with (out_dir / "final_scalar_values.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "final_step", "final_value"])
        writer.writerows(final_rows)

    print(f"[OK] extracted scalar tags={len(tags)} from {run_dir} to {out_dir}")


if __name__ == "__main__":
    main()
