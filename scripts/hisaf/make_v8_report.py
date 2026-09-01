"""Collect every V8 evaluation record into one report folder (CSV + markdown + figure).

Reads (latest dir per pattern unless overridden by env vars):
    outputs/v8_eval/v8full_matrix_*      V8FULL_DIR
    outputs/v8_eval/v8noroll_matrix_*    V8NOROLL_DIR
    outputs/v8_eval/v8norisk_matrix_*    V8NORISK_DIR
    outputs/v8_eval/v8godview_matrix_*   V8GODVIEW_DIR
    outputs/v8_eval/pricing_scn17_*      PRICING_LIDAR_DIR
    outputs/v8_eval/pricing_gv_scn17_*   PRICING_GV_DIR
    outputs/paper_results/v8_status.txt  (training provenance, verbatim copy)

Writes to --out (default outputs/v8_report/<stamp>):
    v8_records.csv          every (model, scenario, seed) json flattened
    v8_ablation_summary.md  review document (protocol + 4 tables + attribution + notes)
    v8_ablation_report.png / .pdf   4-panel figure for the review meeting

Usage:  python scripts/hisaf/make_v8_report.py [--out DIR]
        (plain python with matplotlib + numpy; no IsaacLab needed)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEEDS = ["42", "43", "44"]
SCNS = ["16", "17", "18"]
SCN_TITLE = {"16": "scn16 diagonal (in-dist.)", "17": "scn17 head-on (motion-axis OOD)", "18": "scn18 curved (dynamics OOD)"}

MODELS = [
    # key in json filename, label, dir env var, dir glob, bar color
    ("v8godview", "V8-godview (analytic-gaussian front end)", "V8GODVIEW_DIR", "outputs/v8_eval/v8godview_matrix_*", "#f2b06c"),
    ("v8noroll", "V8-noroll (lidar)", "V8NOROLL_DIR", "outputs/v8_eval/v8noroll_matrix_*", "#e6707a"),
    ("v8norisk", "V8-norisk (lidar)", "V8NORISK_DIR", "outputs/v8_eval/v8norisk_matrix_*", "#7aa6e6"),
    ("v8full", "V8-full (lidar)", "V8FULL_DIR", "outputs/v8_eval/v8full_matrix_*", "#2e7d32"),
]
PRICING = [
    ("lidar", "V8-full (lidar)", "PRICING_LIDAR_DIR", "outputs/v8_eval/pricing_scn17_*"),
    ("godview", "V8-godview", "PRICING_GV_DIR", "outputs/v8_eval/pricing_gv_scn17_*"),
]


def latest(env_name: str, pattern: str) -> str:
    v = os.environ.get(env_name, "").strip()
    if v:
        return v
    ds = sorted(glob.glob(pattern))
    return ds[-1] if ds else ""


def read_cell(root: str, key: str, scn: str, seed: str):
    f = os.path.join(root, "json", f"{key}_scn{scn}_seed{seed}.json")
    try:
        d = json.load(open(f))
    except Exception:
        return None
    dc = max(float(d.get("done_count", 0)), 1.0)
    r = {
        "done": dc,
        "succ": d.get("success_count", 0) / dc * 100,
        "coll": d.get("collision_count", 0) / dc * 100,
        "oor": d.get("out_of_road_count", 0) / dc * 100,
        "fall": d.get("fall_count", 0) / dc * 100,
        "tmo": d.get("timeout_count", 0) / dc * 100,
    }
    r["allfail"] = r["coll"] + r["oor"] + r["fall"]
    return r


def agg(cells):
    cells = [c for c in cells if c]
    if not cells:
        return None
    out = {}
    for k in ("succ", "coll", "oor", "fall", "tmo", "allfail"):
        vals = [c[k] for c in cells]
        out[k] = statistics.mean(vals)
        out[k + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    out["n"] = len(cells)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.out or os.path.join("outputs", "v8_report", stamp)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- gather ----------------
    dirs = {}
    rows_csv = []
    M = {}  # M[(key, scn)] = agg dict
    for key, label, env, pat, _c in MODELS:
        root = latest(env, pat)
        dirs[key] = root
        for scn in SCNS:
            cells = []
            for sd in SEEDS:
                c = read_cell(root, key, scn, sd) if root else None
                if c:
                    rows_csv.append(dict(kind="matrix", model=key, label=label, scenario=scn, seed=sd, source=root, **c))
                cells.append(c)
            M[(key, scn)] = agg(cells)
    P = {}  # P[(model, src)] = agg
    for pkey, plabel, env, pat in PRICING:
        root = latest(env, pat)
        dirs["pricing_" + pkey] = root
        for src in ("zero", "learned", "oracle"):
            cells = []
            for sd in SEEDS:
                c = read_cell(root, src, "17", sd) if root else None
                if c:
                    rows_csv.append(dict(kind="pricing", model=pkey, label=plabel, scenario="17", seed=sd, source=root, token=src, **c))
                cells.append(c)
            P[(pkey, src)] = agg(cells)

    with open(os.path.join(out_dir, "v8_records.csv"), "w", newline="") as f:
        cols = ["kind", "model", "label", "token", "scenario", "seed", "done", "succ", "coll", "oor", "fall", "tmo", "allfail", "source"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: r.get(k, "") for k in cols})

    # ---------------- attribution numbers (scn17) ----------------
    def gv(key, scn="17", metric="allfail"):
        m = M.get((key, scn))
        return m[metric] if m else float("nan")

    chain = {
        "gvw": gv("v8godview"), "full": gv("v8full"),
        "noroll": gv("v8noroll"), "norisk": gv("v8norisk"),
        "zero_l": P.get(("lidar", "zero"), {}).get("allfail", float("nan")),
        "orc_l": P.get(("lidar", "oracle"), {}).get("allfail", float("nan")),
        "zero_g": P.get(("godview", "zero"), {}).get("allfail", float("nan")),
        "orc_g": P.get(("godview", "oracle"), {}).get("allfail", float("nan")),
        "lrn_g": P.get(("godview", "learned"), {}).get("allfail", float("nan")),
    }

    # ---------------- markdown ----------------
    md = []
    md.append(f"# HiSAF V8 消融数据汇总 (生成 {stamp})\n")
    md.append("## 评估协议\n")
    md.append("每格 = 1024 env x >=3000 episodes, 评估种子 42/43/44 (表内 +-std 为评估种子间波动), "
              "障碍速度 0.90-1.90 m/s, distractor 开启. 全部模型同一 V8 环境: 窗口 +-4 m / 32x32, distractor 带 |y| 2.1-3.3, "
              "同奖励/PPO/场景集; 差异仅在感知前端与预测机构开关. allfail = coll + OOR + fall.\n")
    md.append("**重要脚注: 每个变体目前 1 个训练种子 (seed42); v8full seed43/44 训练中, 到位后主行升级为 3 训练种子.**\n")
    md.append("## 表1 行为矩阵 (allfail%, 越低越好)\n")
    md.append("| model | scn16 | scn17 | scn18 |")
    md.append("|---|---|---|---|")
    for key, label, _e, _p, _c in MODELS:
        cells = []
        for scn in SCNS:
            m = M.get((key, scn))
            cells.append(f"{m['allfail']:.1f}" if m else "-")
        md.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    md.append("\n## 表2 行为矩阵明细 (succ / coll / OOR / fall / tmo, %)\n")
    for scn in SCNS:
        md.append(f"\n### {SCN_TITLE[scn]}\n")
        md.append("| model | succ | coll | OOR | fall | tmo | allfail |")
        md.append("|---|---|---|---|---|---|---|")
        for key, label, _e, _p, _c in MODELS:
            m = M.get((key, scn))
            if not m:
                md.append(f"| {label} | - | - | - | - | - | - |")
                continue
            md.append(f"| {label} | {m['succ']:.1f}+-{m['succ_sd']:.1f} | {m['coll']:.1f}+-{m['coll_sd']:.1f} | "
                      f"{m['oor']:.1f} | {m['fall']:.1f} | {m['tmo']:.1f} | **{m['allfail']:.1f}** |")
    md.append("\n## 表3 token 定价 (scn17, 同一 ckpt 仅推理期 token 源不同, allfail%)\n")
    md.append("| model | zero (踢除) | learned (正常) | oracle (真值上界) |")
    md.append("|---|---|---|---|")
    for pkey, plabel, _e, _p in PRICING:
        vals = [P.get((pkey, s)) for s in ("zero", "learned", "oracle")]
        md.append("| " + plabel + " | " + " | ".join(f"{v['allfail']:.1f}" if v else "-" for v in vals) + " |")
    md.append("\n## 表4 scn17 组件归因 (allfail, pp; 全部 V8 内部对照)\n")
    md.append(f"- V8-full (激光, 完整模型): **{chain['full']:.1f}**")
    md.append(f"- 感知前端: godview {chain['gvw']:.1f} -> lidar {chain['full']:.1f}, 激光前端+传感器一致目标净收益 **{chain['gvw']-chain['full']:.1f} pp**")
    md.append(f"- 预测机构 (训练期): 全拆 (noroll) {chain['noroll']:.1f}, 代价 **{chain['noroll']-chain['full']:.1f} pp**;"
              f" 其中 表征塑形 {chain['noroll']-chain['norisk']:.1f} (norisk {chain['norisk']:.1f} vs noroll) + 决策条件化 {chain['norisk']-chain['full']:.1f} (full vs norisk)")
    md.append(f"- 预测通道 (推理期): zero token {chain['zero_l']:.1f}, 当场摘除代价 **{chain['zero_l']-chain['full']:.1f} pp**")
    md.append(f"- 预测质量上界: oracle token {chain['orc_l']:.1f}, 剩余可提升空间 **{chain['full']-chain['orc_l']:.1f} pp**")
    md.append(f"- godview 定价对照: zero {chain['zero_g']:.1f} / learned {chain['lrn_g']:.1f} / oracle {chain['orc_g']:.1f}"
              f"  (同为真值未来, lidar 渲染 {chain['orc_l']:.1f} vs godview 渲染 {chain['orc_g']:.1f}: 月牙表征增益 {chain['orc_g']-chain['orc_l']:.1f} pp)")
    md.append("\n## 结论要点\n")
    md.append("1. V8-full 在三个场景 allfail 3.0 / 34.1 / 2.6; 激光前端相对 godview 在 scn17 净赚 10.2 pp, 分布内仅付 1.5 pp (scn16 3.0 vs 1.5).")
    md.append("2. 预测机构训练期贡献 16.4 pp (noroll 50.5 vs full 34.1), 拆为 监督塑形 9.3 + 决策条件化 7.1, 两半皆显著.")
    md.append("3. 定价: 推理期摘除预测 (zero) 代价 35.6 pp 且两前端一致 (~36 pp), 策略深度依赖该通道.")
    md.append("4. oracle 上界: lidar 17.0 vs godview 42.4 -- 同样的真值未来, 月牙(表面)渲染比中心高斯多释放 25.4 pp, 表征本身更可用.")
    md.append("5. learned-oracle 差距: godview ~0 (预测已饱和), lidar 17.1 pp (月牙朝向旋转/遮挡事件的可预测性缺口) -> future work 定量依据.")
    md.append("\n## 数据来源目录\n")
    for k, v in dirs.items():
        md.append(f"- {k}: `{v or '缺失'}`")
    st = "outputs/paper_results/v8_status.txt"
    if os.path.exists(st):
        md.append("\n## 训练台账 (v8_status.txt 原文摘录)\n```")
        md.append(open(st).read().strip())
        md.append("```")
    with open(os.path.join(out_dir, "v8_ablation_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # ---------------- figure ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle("HiSAF V8: main results, ablations and token pricing  (allfail% = collision+out-of-road+fall, lower is better)", fontsize=12)

    # (A) grouped bars: allfail per scenario x model
    ax = axes[0][0]
    n_m = len(MODELS)
    width = 0.8 / n_m
    for i, (key, label, _e, _p, color) in enumerate(MODELS):
        xs, ys, es = [], [], []
        for j, scn in enumerate(SCNS):
            m = M.get((key, scn))
            if not m:
                continue
            xs.append(j + (i - (n_m - 1) / 2) * width)
            ys.append(m["allfail"])
            es.append(m["allfail_sd"])
        b = ax.bar(xs, ys, width=width * 0.92, color=color, label=label, yerr=es, capsize=1.5, error_kw={"lw": 0.8})
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax.set_xticks(range(len(SCNS)))
    ax.set_xticklabels([SCN_TITLE[s] for s in SCNS], fontsize=8)
    ax.set_ylabel("allfail %")
    ax.set_title("(A) Behaviour matrix: V8 variants x 3 scenarios", fontsize=10)
    ax.legend(fontsize=7.5, ncol=1)
    ax.set_ylim(0, 60)
    ax.grid(axis="y", alpha=0.25)

    # (B) scn17 ladder
    ax = axes[0][1]
    ladder = [
        ("oracle token (upper bound)", chain["orc_l"], "#1b5e20"),
        ("V8-full (lidar)", chain["full"], "#2e7d32"),
        ("V8-norisk", chain["norisk"], "#7aa6e6"),
        ("V8-godview", chain["gvw"], "#f2b06c"),
        ("V8-noroll (reactive)", chain["noroll"], "#e6707a"),
        ("zero token (channel removed)", chain["zero_l"], "#9e9e9e"),
    ]
    ys = range(len(ladder))
    ax.barh(list(ys), [v for _l, v, _c in ladder], color=[c for _l, _v, c in ladder])
    for y, (_l, v, _c) in zip(ys, ladder):
        ax.text(v + 0.8, y, f"{v:.1f}", va="center", fontsize=8)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([l for l, _v, _c in ladder], fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(ladder) - 0.4, -0.6)
    ax.set_xlabel("scn17 allfail %")
    ax.set_title("(B) scn17 ladder: one checkpoint family, every intervention", fontsize=10)
    ax.grid(axis="x", alpha=0.25)

    # (C) training-time ablation decomposition
    ax = axes[1][0]
    steps = [
        ("V8-full\n(prediction + conditioning)", chain["full"], None, "#2e7d32"),
        ("V8-norisk\n(remove decision conditioning)", chain["norisk"], chain["norisk"] - chain["full"], "#7aa6e6"),
        ("V8-noroll\n(remove prediction entirely)", chain["noroll"], chain["noroll"] - chain["norisk"], "#e6707a"),
    ]
    xs = range(len(steps))
    ax.bar(list(xs), [v for _l, v, _d, _c in steps], color=[c for _l, _v, _d, c in steps], width=0.55)
    for x, (_l, v, d, _c) in zip(xs, steps):
        ax.text(x, v + 1.0, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold")
        if d is not None:
            ax.annotate(f"{d:+.1f} pp", xy=(x - 0.5, (v + steps[x - 1][1]) / 2 + 3.5), ha="center", fontsize=9, color="#c62828")
            ax.annotate("", xy=(x - 0.22, v), xytext=(x - 0.78, steps[x - 1][1]), arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.2))
    ax.axhline(chain["orc_l"], color="#1b5e20", ls="--", lw=1)
    ax.text(1.0, chain["orc_l"] + 0.8, f"oracle-token upper bound = {chain['orc_l']:.1f}", fontsize=8, color="#1b5e20", ha="center")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([l for l, _v, _d, _c in steps], fontsize=8.5)
    ax.set_ylabel("scn17 allfail %")
    ax.set_title(f"(C) Training-time ablation: conditioning (+{chain['norisk']-chain['full']:.1f}) then shaping (+{chain['noroll']-chain['norisk']:.1f})", fontsize=10)
    ax.set_ylim(0, 60)
    ax.grid(axis="y", alpha=0.25)

    # (D) pricing
    ax = axes[1][1]
    srcs = ["zero", "learned", "oracle"]
    colors = {"lidar": "#2e7d32", "godview": "#f2b06c"}
    for i, (pkey, plabel, _e, _p) in enumerate(PRICING):
        xs, ys = [], []
        for j, s in enumerate(srcs):
            v = P.get((pkey, s))
            if not v:
                continue
            xs.append(j + (i - 0.5) * 0.34)
            ys.append(v["allfail"])
        ax.bar(xs, ys, width=0.31, color=colors[pkey], label=plabel)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.0, f"{y:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(srcs)))
    ax.set_xticklabels(["zero\n(remove channel)", "learned\n(normal)", "oracle\n(ground-truth futures)"], fontsize=8.5)
    ax.set_ylabel("scn17 allfail %")
    ax.set_title("(D) Token pricing: same checkpoint, token source switched at inference", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 88)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.965))
    png = os.path.join(out_dir, "v8_ablation_report.png")
    fig.savefig(png, dpi=150)
    fig.savefig(os.path.join(out_dir, "v8_ablation_report.pdf"))
    plt.close(fig)

    print(f"[REPORT] {out_dir}")
    print(f"  v8_records.csv           ({len(rows_csv)} rows)")
    print("  v8_ablation_summary.md")
    print("  v8_ablation_report.png / .pdf")
    missing = [k for k, v in dirs.items() if not v]
    if missing:
        print("  [WARN] 缺目录:", ", ".join(missing))


if __name__ == "__main__":
    main()
