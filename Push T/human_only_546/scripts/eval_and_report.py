"""Isolated evaluation, summary_table.csv maintenance, PJ chart generation, and experiment_log.md
updater for pure-human Push-T ACT experiments (D:\MachineL_PJ_Env\pusht_human_only)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
if Path(r"D:\MachineL_PJ_Env\cache").is_dir():
    os.environ.setdefault("HF_HOME", r"D:\MachineL_PJ_Env\cache\huggingface")
    os.environ.setdefault("TORCH_HOME", r"D:\MachineL_PJ_Env\cache\torch")
    os.environ.setdefault("PIP_CACHE_DIR", r"D:\MachineL_PJ_Env\cache\pip")
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PYTHON_EXE = Path(sys.executable)
HUMAN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUMAN_ROOT / "scripts"))
from train_human import resolve_repo_root  # noqa: E402

OUTPUTS_DIR = HUMAN_ROOT / "outputs"
REPORTS_DIR = HUMAN_ROOT / "reports"
SUMMARY_CSV = REPORTS_DIR / "summary_table.csv"
NOTES_MD = REPORTS_DIR / "round_notes.md"

SUMMARY_FIELDS = [
    "timestamp",
    "round_name",
    "phase",
    "checkpoint_step",
    "eval_tag",
    "seeds",
    "chunk_size",
    "action_steps",
    "blend_steps",
    "blend_curve",
    "lr",
    "kl_weight",
    "batch_size",
    "vision_backbone",
    "wins",
    "total",
    "success_rate_pct",
    "wilson_lo_pct",
    "wilson_hi_pct",
    "mean_peak_cov_pct",
    "mean_final_cov_pct",
    "sustained_contact",
    "n_success",
    "n_goal_without_hold",
    "n_sustained_80_90",
    "n_sustained_lt80",
    "n_brief_contact",
    "n_no_contact",
    "pre_contact_boundary_p95_med_mm",
    "pre_contact_tip_d2_p95_med_mm",
    "elapsed_s",
    "model_sha256_12",
    "checkpoint_path",
    "eval_dir",
    "command",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def classify_outcome(row: dict) -> str:
    if str(row["success"]).lower() == "true":
        return "success"
    if not row.get("first_contact_s"):
        return "no_contact"
    if not row.get("first_sustained_contact_s"):
        return "brief_contact"
    peak = float(row["peak_coverage"])
    if peak >= 0.90:
        return "goal_without_hold"
    if peak >= 0.80:
        return "sustained_80_90"
    return "sustained_lt80"


def parse_float_list(rows: list[dict], key: str) -> list[float]:
    vals = []
    for r in rows:
        v = r.get(key)
        if v not in (None, "", "None", "nan"):
            try:
                f = float(v)
                if math.isfinite(f):
                    vals.append(f)
            except ValueError:
                pass
    return vals


def analyze_results_csv(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    total = len(rows)
    counts = Counter(classify_outcome(r) for r in rows)
    wins = counts["success"]
    lo, hi = wilson_ci(wins, total)
    peaks = [float(r["peak_coverage"]) for r in rows]
    finals = [float(r["final_coverage"]) for r in rows]
    sustained = sum(1 for r in rows if r.get("first_sustained_contact_s") not in (None, "", "None"))
    b_p95 = parse_float_list(rows, "pre_contact_boundary_p95_mm")
    t_d2 = parse_float_list(rows, "pre_contact_tip_d2_p95_mm")

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": round(100.0 * wins / total, 1) if total else 0.0,
        "wilson_lo_pct": round(100.0 * lo, 1),
        "wilson_hi_pct": round(100.0 * hi, 1),
        "mean_peak_cov_pct": round(100.0 * float(np.mean(peaks)), 1) if peaks else 0.0,
        "mean_final_cov_pct": round(100.0 * float(np.mean(finals)), 1) if finals else 0.0,
        "sustained_contact": sustained,
        "n_success": counts["success"],
        "n_goal_without_hold": counts["goal_without_hold"],
        "n_sustained_80_90": counts["sustained_80_90"],
        "n_sustained_lt80": counts["sustained_lt80"],
        "n_brief_contact": counts["brief_contact"],
        "n_no_contact": counts["no_contact"],
        "pre_contact_boundary_p95_med_mm": round(float(np.median(b_p95)), 2) if b_p95 else "",
        "pre_contact_tip_d2_p95_med_mm": round(float(np.median(t_d2)), 2) if t_d2 else "",
        "rows": rows,
    }


def compare_paired_runs(baseline_csv: Path, candidate_csv: Path) -> dict:
    with baseline_csv.open("r", encoding="utf-8", newline="") as f:
        base_rows = {int(r["seed"]): r for r in csv.DictReader(f)}
    with candidate_csv.open("r", encoding="utf-8", newline="") as f:
        cand_rows = {int(r["seed"]): r for r in csv.DictReader(f)}
    common = sorted(set(base_rows) & set(cand_rows))
    rescued, lost, final_deltas = [], [], []
    for s in common:
        b_ok = str(base_rows[s]["success"]).lower() == "true"
        c_ok = str(cand_rows[s]["success"]).lower() == "true"
        if not b_ok and c_ok:
            rescued.append(s)
        elif b_ok and not c_ok:
            lost.append(s)
        final_deltas.append(100.0 * (float(cand_rows[s]["final_coverage"]) - float(base_rows[s]["final_coverage"])))
    return {
        "paired_count": len(common),
        "rescued": rescued,
        "lost": lost,
        "net_wins": len(rescued) - len(lost),
        "mean_final_delta_pp": round(float(np.mean(final_deltas)), 2) if final_deltas else 0.0,
    }


def run_evaluation(
    checkpoint_dir: Path,
    eval_dir: Path,
    seed_first: int,
    seed_last: int,
    *,
    action_steps: int,
    blend_steps: int = 0,
    blend_curve: str = "linear",
    device: str = "cuda",
    repo_root: Path | None = None,
) -> tuple[dict, float, str]:
    repo = resolve_repo_root(repo_root)
    eval_script = repo / "Push T" / "scripts" / "evaluate.py"
    eval_resolved = eval_dir.resolve()
    if eval_resolved.is_relative_to(repo):
        raise ValueError(f"Choose an eval_dir outside ACT_simple ({repo}) to keep git status clean.")

    cmd = [
        str(PYTHON_EXE),
        "-B",
        str(eval_script),
        "--checkpoint",
        str(checkpoint_dir),
        "--output",
        str(eval_resolved),
        "--seeds",
        str(seed_first),
        str(seed_last),
        "--device",
        device,
        "--fps",
        "50",
        "--action-steps",
        str(action_steps),
    ]
    if blend_steps > 0:
        cmd.extend(["--chunk-blend-steps", str(blend_steps), "--chunk-blend-curve", blend_curve])

    cmd_str = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    results_csv = eval_resolved / "results.csv"
    if results_csv.is_file():
        print(f"[REUSE EVAL] {results_csv}", flush=True)
        return analyze_results_csv(results_csv), 0.0, cmd_str

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=False, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Evaluation failed (code {proc.returncode}): {cmd_str}")
    return analyze_results_csv(results_csv), elapsed, cmd_str


def append_summary_row(summary_csv: Path, record: dict) -> list[dict]:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if summary_csv.is_file():
        with summary_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    key = (record["round_name"], str(record["checkpoint_step"]), record["eval_tag"], record["seeds"])
    rows = [
        r for r in rows
        if (r["round_name"], str(r["checkpoint_step"]), r["eval_tag"], r["seeds"]) != key
    ]
    clean_rec = {k: record.get(k, "") for k in SUMMARY_FIELDS}
    rows.append(clean_rec)
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def generate_figures(rows: list[dict], figures_dir: Path) -> None:
    if not rows:
        return
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    dev_rows = [r for r in rows if r["phase"] == "dev"]
    if dev_rows:
        # 1. Best dev success rate & mean final coverage per (round, step)
        best_by_ckpt = {}
        for r in dev_rows:
            step_k = f"{int(r['checkpoint_step'])/1000:g}k"
            k = f"{r['round_name']}\n@{step_k}"
            cur = best_by_ckpt.get(k)
            score = (int(r["wins"]), float(r["mean_final_cov_pct"]))
            if cur is None or score > (int(cur["wins"]), float(cur["mean_final_cov_pct"])):
                best_by_ckpt[k] = r

        labels = list(best_by_ckpt.keys())
        succ = [float(best_by_ckpt[k]["success_rate_pct"]) for k in labels]
        fcov = [float(best_by_ckpt[k]["mean_final_cov_pct"]) for k in labels]

        fig, ax = plt.subplots(figsize=(max(8.0, len(labels) * 1.15), 5.0))
        x = np.arange(len(labels))
        ax.plot(x, succ, marker="o", linewidth=2.3, color="#1f77b4", label="Pure-Human Dev Success (%)")
        ax.plot(x, fcov, marker="s", linestyle="--", linewidth=1.8, color="#2ca02c", label="Mean Final Coverage (%)")
        ax.axhline(70.0, color="crimson", linestyle=":", linewidth=1.7, label="Target (70.0%)")
        ax.axhline(68.0, color="#9467bd", linestyle="--", linewidth=1.3, label="Teammate 528 Cont. exec40 (68.0%)")
        ax.axhline(63.3, color="#ff7f0e", linestyle="-.", linewidth=1.3, label="Mixed-Set Dev Best (19/30 = 63.3%)")
        ax.axhline(46.7, color="gray", linestyle="-.", linewidth=1.2, label="Teammate 4060 Baseline (14/30 = 46.7%)")
        for xi, yi in zip(x, succ):
            ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Pure-Human Single-Strategy ACT — Dev Set (2201–2230)")
        ax.legend(loc="lower right", fontsize=7.5)
        fig.tight_layout()
        fig.savefig(figures_dir / "dev_success_progression.png", dpi=180)
        plt.close(fig)

        # 2. Failure stage breakdown stacked bar across best eval of each round
        best_by_round = {}
        for r in dev_rows:
            rn = r["round_name"]
            cur = best_by_round.get(rn)
            score = (int(r["wins"]), float(r["mean_final_cov_pct"]))
            if cur is None or score > (int(cur["wins"]), float(cur["mean_final_cov_pct"])):
                best_by_round[rn] = r

        r_labels = [f"{rn}\n@{int(best_by_round[rn]['checkpoint_step'])//1000}k ({best_by_round[rn]['eval_tag']})" for rn in best_by_round]
        stages = [
            ("n_success", "Success", "#2ca02c"),
            ("n_goal_without_hold", "Peak>=90% No Hold", "#98df8a"),
            ("n_sustained_80_90", "Sustained 80-90%", "#ffbb78"),
            ("n_sustained_lt80", "Sustained <80%", "#ff7f0e"),
            ("n_brief_contact", "Brief Contact", "#d62728"),
            ("n_no_contact", "No Contact", "#7f7f7f"),
        ]
        fig, ax = plt.subplots(figsize=(max(6.8, len(r_labels) * 1.5), 4.8))
        bottom = np.zeros(len(r_labels))
        x = np.arange(len(r_labels))
        for col, name, color in stages:
            vals = np.array([int(best_by_round[rn][col]) for rn in best_by_round], dtype=float)
            ax.bar(x, vals, bottom=bottom, label=name, color=color, width=0.55)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=8)
        ax.set_ylabel("Episodes (out of 30)")
        ax.set_title("Pure-Human ACT: Dev Set Failure Stage Breakdown by Round")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(figures_dir / "failure_stage_breakdown.png", dpi=180)
        plt.close(fig)

        # 3. Action-steps sweep chart on the checkpoint with the most tested action_steps
        by_ckpt_key: dict[tuple[str, str], list[dict]] = {}
        for r in dev_rows:
            if int(r["blend_steps"]) == 0:
                by_ckpt_key.setdefault((r["round_name"], str(r["checkpoint_step"])), []).append(r)
        best_sweep_key = max(by_ckpt_key, key=lambda k: len(by_ckpt_key[k]), default=None)
        if best_sweep_key and len(by_ckpt_key[best_sweep_key]) >= 3:
            s_rows = sorted(by_ckpt_key[best_sweep_key], key=lambda r: int(r["action_steps"]))
            asteps = [int(r["action_steps"]) for r in s_rows]
            srates = [float(r["success_rate_pct"]) for r in s_rows]
            fcovs = [float(r["mean_final_cov_pct"]) for r in s_rows]
            fig, ax = plt.subplots(figsize=(7.2, 4.5))
            ax.plot(asteps, srates, marker="o", linewidth=2.2, label="Dev Success Rate (%)")
            ax.plot(asteps, fcovs, marker="s", linestyle="--", linewidth=1.8, label="Mean Final Coverage (%)")
            for ax_i, sy_i in zip(asteps, srates):
                ax.annotate(f"{sy_i:.1f}%", (ax_i, sy_i), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
            ax.axhline(70.0, color="crimson", linestyle=":", linewidth=1.4, label="Target (70%)")
            ax.set_xlabel("Execution Window action_steps (at 50 Hz)")
            ax.set_ylabel("Percentage (%)")
            ax.set_ylim(0, 100)
            ax.set_title(f"Execution Window Sweep ({best_sweep_key[0]} @{best_sweep_key[1]}, Hard Switch)")
            ax.legend(loc="lower right", fontsize=8)
            fig.tight_layout()
            fig.savefig(figures_dir / "action_steps_sweep.png", dpi=180)
            plt.close(fig)


def write_experiment_log(rows: list[dict], reports_dir: Path, dataset_info: dict | None = None) -> None:
    log_path = reports_dir / "experiment_log.md"
    notes_text = NOTES_MD.read_text(encoding="utf-8") if NOTES_MD.is_file() else ""

    lines = [
        "# Panda Push-T 纯单一策略人类示范 ACT 优化实验日志",
        "",
        f"- **更新时间**：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- **硬件与环境**：RTX 4060 Laptop (8 GB)、Python 3.10.22、MuJoCo 3.14.0、LeRobot 0.3.3、PyTorch 2.7.1+cu128",
        "- **人类采集策略特征**：纯单人单一模态策略——先在目标区外对齐 T 块旋转角度，再平行直线推入目标并稳态驻留",
        "- **评估与盲测隔离口径**：50 Hz、40 秒超时、90% 覆盖率连续保持 0.5 秒计成功；开发集固定 `2201–2230`（30 局）；独立盲测从全新未污染种子段 `3501–3550`（50 局）起用（后续创新高顺延 `3601–3650`）。",
        "- **跨实验对标基线**：",
        "  - 队友 4060 原 75k 基线：开发集 `2201–2230` **14/30 (46.7%)**；5090 盲测 `3201–3250` **28/50 (56.0%)**；",
        "  - 队友 528 清洗集继续训练（`action_steps=40`）最新进展：**68.0%**；",
        "  - 本机混合数据集（`pusht_auto_opt`）：开发集最高 **19/30 (63.3%)**；盲测 `3301–3350`（593 条）**32/50 (64.0%)**、`3401–3450`（660 条）**28/50 (56.0%)**；",
        "  - 验收目标线：开发集 **21/30 (70.0%)** / 盲测 **35/50 (70.0%)**。",
    ]
    if dataset_info:
        lines.append(
            f"- **全量纯自采训练集**：`{dataset_info.get('name', '')}` — **{dataset_info.get('total_episodes', '?')}** 条合格人类示范（源自 701 条自采 50 Hz 动作复放清洗）、**{dataset_info.get('total_frames', '?')}** 帧（50 Hz）"
        )
    lines.append("")

    dev_rows = [r for r in rows if r["phase"] == "dev"]
    blind_rows = [r for r in rows if r["phase"] == "blind"]

    lines.extend([
        "## 一、开发集评估总表（`2201–2230`，30 局）",
        "",
        "| 轮次 | 步数 | 推理配置 | chunk/exec | lr / kl | 成功 | Wilson 95% | 平均峰值 | 平均最终 | 持续接触 | ≥90%未保 | 80-90% | <80% | 短触/无触 | 换块跳变P95(mm) | SHA256(前12) |",
        "| --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ])
    for r in dev_rows:
        lines.append(
            f"| {r['round_name']} | {r['checkpoint_step']} | {r['eval_tag']} | {r['chunk_size']}/{r['action_steps']} | "
            f"{r['lr']}/{r['kl_weight']} | **{r['wins']}/{r['total']} ({r['success_rate_pct']}%)** | "
            f"[{r['wilson_lo_pct']}%, {r['wilson_hi_pct']}%] | {r['mean_peak_cov_pct']}% | {r['mean_final_cov_pct']}% | "
            f"{r['sustained_contact']}/{r['total']} | {r['n_goal_without_hold']} | {r['n_sustained_80_90']} | "
            f"{r['n_sustained_lt80']} | {r['n_brief_contact']}/{r['n_no_contact']} | "
            f"{r['pre_contact_boundary_p95_med_mm']} | `{r['model_sha256_12']}` |"
        )

    if blind_rows:
        lines.extend([
            "",
            "## 二、独立盲测总表（每批 50 局未见种子，严格不参与调参）",
            "",
            "| 轮次 | 步数 | 种子段 | 推理配置 | 成功率 | Wilson 95% | 平均峰值 | 平均最终 | 持续接触 | 接触后<90% | 达标未保 | SHA256(前12) |",
            "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for r in blind_rows:
            below90 = int(r["n_sustained_80_90"]) + int(r["n_sustained_lt80"])
            lines.append(
                f"| {r['round_name']} | {r['checkpoint_step']} | `{r['seeds']}` | {r['eval_tag']} | "
                f"**{r['wins']}/{r['total']} ({r['success_rate_pct']}%)** | "
                f"[{r['wilson_lo_pct']}%, {r['wilson_hi_pct']}%] | {r['mean_peak_cov_pct']}% | "
                f"{r['mean_final_cov_pct']}% | {r['sustained_contact']}/{r['total']} | {below90} | "
                f"{r['n_goal_without_hold']} | `{r['model_sha256_12']}` |"
            )

    if notes_text.strip():
        lines.extend(["", "## 三、逐轮 `traces/` 物理诊断与开放调参记录", "", notes_text.strip()])

    lines.extend([
        "",
        "## 四、可视化图表索引",
        "- 开发集进度与基线对照曲线：`reports/figures/dev_success_progression.png`",
        "- 各轮失败阶段堆叠对比：`reports/figures/failure_stage_breakdown.png`",
        "- 执行窗口 `action_steps` 宽谱消融曲线：`reports/figures/action_steps_sweep.png`",
        "- 逐轮 `traces/` 初始角度与残差分布图：`reports/figures/trace_diag_*.png`",
        "",
    ])
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to ACT_simple repository")
    parser.add_argument("--checkpoint", type=Path, required=True, help="pretrained_model directory")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--round-name", type=str, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--phase", choices=("dev", "blind"), default="dev")
    parser.add_argument("--seeds", type=int, nargs=2, default=[2201, 2230])
    parser.add_argument("--action-steps", type=int, required=True)
    parser.add_argument("--blend-steps", type=int, default=0)
    parser.add_argument("--blend-curve", type=str, default="linear")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dataset", type=Path, default=HUMAN_ROOT / "data" / "human_only_verified_v2")
    args = parser.parse_args()

    ckpt = args.checkpoint.resolve()
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    chunk_size = int(cfg["chunk_size"])
    lr = cfg.get("optimizer_lr", "")
    kl_weight = cfg.get("kl_weight", "")
    backbone = cfg.get("vision_backbone", "resnet18")

    eval_tag = f"exec{args.action_steps}" + (f"_{args.blend_curve}{args.blend_steps}" if args.blend_steps > 0 else "_hard")
    metrics, elapsed, cmd_str = run_evaluation(
        ckpt,
        args.eval_dir,
        args.seeds[0],
        args.seeds[1],
        action_steps=args.action_steps,
        blend_steps=args.blend_steps,
        blend_curve=args.blend_curve,
        repo_root=args.repo_root,
    )
    sha = sha256_file(ckpt / "model.safetensors")[:12]
    rec = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "round_name": args.round_name,
        "phase": args.phase,
        "checkpoint_step": args.step,
        "eval_tag": eval_tag,
        "seeds": f"{args.seeds[0]}-{args.seeds[1]}",
        "chunk_size": chunk_size,
        "action_steps": args.action_steps,
        "blend_steps": args.blend_steps,
        "blend_curve": args.blend_curve if args.blend_steps > 0 else "none",
        "lr": lr,
        "kl_weight": kl_weight,
        "batch_size": args.batch_size,
        "vision_backbone": backbone,
        "elapsed_s": round(elapsed, 1),
        "model_sha256_12": sha,
        "checkpoint_path": str(ckpt),
        "eval_dir": str(args.eval_dir.resolve()),
        "command": cmd_str,
        **{k: v for k, v in metrics.items() if k != "rows"},
    }
    all_rows = append_summary_row(SUMMARY_CSV, rec)

    ds_info = None
    info_p = args.dataset.resolve() / "meta" / "info.json"
    if info_p.is_file():
        inf = json.loads(info_p.read_text(encoding="utf-8"))
        ds_info = {
            "name": args.dataset.resolve().name,
            "total_episodes": inf["total_episodes"],
            "total_frames": inf["total_frames"],
        }

    generate_figures(all_rows, REPORTS_DIR / "figures")
    write_experiment_log(all_rows, REPORTS_DIR, ds_info)
    print(
        f"[LOGGED] {args.round_name} @{args.step} ({eval_tag}, seeds={rec['seeds']}): "
        f"{rec['wins']}/{rec['total']} ({rec['success_rate_pct']}%), "
        f"peak={rec['mean_peak_cov_pct']}%, final={rec['mean_final_cov_pct']}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
