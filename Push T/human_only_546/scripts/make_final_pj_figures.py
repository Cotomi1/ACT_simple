"""Generate publication-ready PJ report comparison charts in reports/figures/ and regenerate experiment_log.md."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HUMAN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUMAN_ROOT / "scripts"))

from eval_and_report import REPORTS_DIR, SUMMARY_CSV, generate_figures, wilson_ci, write_experiment_log  # noqa: E402


def make_extra_pj_figures(rows: list[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Cross-experiment 50-episode Blind Test Comparison (with Wilson 95% CI error bars)
    benchmarks = [
        ("528 Planner\nBase (75k)\n[3201-3250]", 28, 50, "#7f7f7f"),
        ("Mixed 593\n(528+65 Hum)\n[3301-3350]", 32, 50, "#ff7f0e"),
        ("Mixed 660\n(528+132 Hum)\n[3401-3450]", 28, 50, "#ffbb78"),
        ("528 Planner\nCont. (exec40)\n[Teammate]", 34, 50, "#9467bd"),
        ("Pure Human 546\nR1: c60 kl10 60k\n[3501-3550]", 38, 50, "#6baed6"),
        ("Pure Human 546\nR2: c60 kl10 70k\n[3601-3650]", 46, 50, "#3182bd"),
        ("Pure Human 546\nR3: ft kl2 nopause\n[3701-3750]", 45, 50, "#2ca02c"),
        ("Pure Human 546\nR4: c90 kl2 70k\n[3801-3850]", 48, 50, "#1b7837"),
    ]

    labels = [b[0] for b in benchmarks]
    rates = [100.0 * b[1] / b[2] for b in benchmarks]
    err_lo, err_hi = [], []
    for _, w, n, _ in benchmarks:
        lo, hi = wilson_ci(w, n)
        p = 100.0 * w / n
        err_lo.append(p - 100.0 * lo)
        err_hi.append(100.0 * hi - p)
    colors = [b[3] for b in benchmarks]

    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, rates, color=colors, width=0.62, edgecolor="black", linewidth=0.6, alpha=0.92)
    ax.errorbar(x, rates, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4)
    ax.axhline(70.0, color="crimson", linestyle="--", linewidth=1.6, label="Project Acceptance Target (70.0%)")

    for rect, (_, w, n, _), r, eh in zip(bars, benchmarks, rates, err_hi):
        ax.annotate(
            f"{r:.1f}%\n({w}/{n})",
            (rect.get_x() + rect.get_width() / 2, r + eh),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Closed-Loop Blind Test Success Rate (%)", fontsize=10)
    ax.set_title("Panda Push-T ACT: Mixed Planner Demos vs. Pure Single-Strategy Human Demos (50-Episode Blind Sets)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "blind_cross_experiment_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Execution window scaling comparison across Rounds (chunk=60 vs chunk=90)
    dev_rows = [r for r in rows if r["phase"] == "dev" and int(r["blend_steps"]) == 0]
    series = [
        ("round1_c60_kl10_60k", "60000", "R1: chunk=60, kl=10 (60k)", "#6baed6", "o"),
        ("round2_resume_c60_to80k", "70000", "R2: chunk=60, kl=10 (70k)", "#3182bd", "s"),
        ("round3_ft70k_lr3e6_kl2_nopause_15k", "15000", "R3: chunk=60, kl=2, no-pause (ft)", "#2ca02c", "^"),
        ("round4_c90_kl2_nopause_70k", "70000", "R4: chunk=90, kl=2, no-pause (70k)", "#d95f02", "D"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for rname, step_s, label, col, mk in series:
        sub = sorted(
            [r for r in dev_rows if r["round_name"] == rname and str(r["checkpoint_step"]) == step_s],
            key=lambda r: int(r["action_steps"]),
        )
        if len(sub) >= 3:
            xs = [int(r["action_steps"]) for r in sub]
            ys = [float(r["success_rate_pct"]) for r in sub]
            ax.plot(xs, ys, marker=mk, linewidth=2.2, markersize=6.5, color=col, label=label)
            for xi, yi in zip(xs, ys):
                if yi >= 86.0 or xi in (15, 60):
                    ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)

    ax.axhline(70.0, color="crimson", linestyle=":", linewidth=1.5, label="Target (70.0%)")
    ax.set_xlabel("Open-Loop Execution Window action_steps (at 50 Hz)", fontsize=10)
    ax.set_ylabel("Dev Set (2201–2230) Success Rate (%)", fontsize=10)
    ax.set_ylim(-3, 108)
    ax.set_title("Execution Horizon Scaling Across Pure-Human ACT Rounds (Hard Switch)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "chunk60_vs_chunk90_window_curve.png", dpi=220)
    plt.close(fig)


def main() -> None:
    with SUMMARY_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    info = json.loads((HUMAN_ROOT / "data" / "human_only_verified_v2" / "meta" / "info.json").read_text(encoding="utf-8"))
    ds_info = {
        "name": "human_only_verified_v2",
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
    }
    generate_figures(rows, REPORTS_DIR / "figures")
    make_extra_pj_figures(rows, REPORTS_DIR / "figures")
    write_experiment_log(rows, REPORTS_DIR, ds_info)
    print("Successfully generated all final PJ figures and updated experiment_log.md!")


if __name__ == "__main__":
    main()
