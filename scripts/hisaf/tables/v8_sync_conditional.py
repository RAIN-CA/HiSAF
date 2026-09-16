"""Encounter-conditional success for the synchronised campaign (2026-09-07).
e(tier, scn) = 1 - NoAdapter success; s_enc = (s - (1-e)) / e, assuming non-encounter episodes succeed for every system.
Usage: python3 v8_sync_conditional.py [--root outputs/eval_sync]"""
import argparse, glob, json, os, re, statistics
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("EVAL_ROOT", "outputs/eval_sync"))
args = ap.parse_args()
TIERS = ["std", "fast", "vfast"]
cells = defaultdict(list)  # (system, tier, scn, train_seed) -> [success% over eval seeds]
for f in sorted(glob.glob(os.path.join(args.root, "*_matrix_*", "json", "*_scn*_seed*.json"))):
    d = os.path.basename(os.path.dirname(os.path.dirname(f)))
    m = re.match(r"(.+?)_scn(\d+)_seed(\d+)\.json$", os.path.basename(f))
    if m is None:
        continue
    key, scn = m.group(1), m.group(2)
    tier = next((t for t in ("vfast", "fast", "std") if re.search(rf"(?:^|_){t}(?:_|$)", d)), "std")
    ms = re.search(r"_s(\d+)(?:_|$)", d)
    sp = re.search(r"_spd([0-9.]+)", d)
    system = f"{key}@{sp.group(1)}" if sp else key
    try:
        j = json.load(open(f))
    except Exception:
        continue
    dc = max(float(j.get("done_count", 0)), 1.0)
    cells[(system, tier, scn, ms.group(1) if ms else "-")].append(j.get("success_count", 0) / dc * 100)


def mean_success(system, tier, scn):
    per = [statistics.mean(v) for (s, t, c, _), v in cells.items() if s == system and t == tier and c == scn]
    return statistics.mean(per) if per else None


systems = sorted({k[0] for k in cells if not k[0] == "noadapter"}, key=lambda s: (0 if s.startswith("v8full") else 1 if s.startswith("c2ray") else 2, s))
print(f"root={args.root}  encounter-conditional success % (e = 1 - NoAdapter success); raw success in brackets")
for scn in ("16", "17", "18"):
    print("\n" + "=" * 92 + f"\n  scn{scn}   encounter rate e: " + "  ".join(
        f"{t}={1 - (mean_success('noadapter', t, scn) or 0) / 100:.3f}" for t in TIERS) + "\n" + "=" * 92)
    print(f"{'system':<18}" + "".join(f"{t:>24}" for t in TIERS))
    for s in systems:
        row = f"{s:<18}"
        for t in TIERS:
            na, v = mean_success("noadapter", t, scn), mean_success(s, t, scn)
            if na is None or v is None:
                row += f"{'-':>24}"; continue
            e = max(1 - na / 100, 1e-6)
            row += f"{(v - (100 - e * 100)) / e:>12.1f} [{v:5.1f}]     "[:24].rjust(24)
        print(row)
