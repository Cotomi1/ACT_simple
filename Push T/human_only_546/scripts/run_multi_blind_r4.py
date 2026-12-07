"""Evaluate locked Round 4 champion (round4_c90_kl2_nopause_70k @70000, exec60_hard)
across 4 additional fresh 50-seed blind blocks (3901-3950, 4001-4050, 4101-4150, 4201-4250)
to measure true population mean, cross-batch std, and N=250 pooled Wilson 95% CI."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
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

from deep_trace_diagnose import diagnose_eval_dir  # noqa: E402
from eval_and_report import REPORTS_DIR, SUMMARY_CSV, wilson_ci, write_experiment_log  # noqa: E402

CKPT = HUMAN_ROOT / "outputs" / "round4_c90_kl2_nopause_70k" / "checkpoints" / "070000" / "pretrained_model"
BLOCKS = [
    (3801, 3850),  # already evaluated, reused cleanly
    (3901, 3950),
    (4001, 4050),
    (4101, 4150),
    (4201, 4250),
]


def main() -> None:
    block_summaries = []
    pooled_modes: Counter = Counter()
    pooled_large_yaw = [0, 0]  # [wins, total]
    pooled_small_yaw = [0, 0]

    for s0, s1 in BLOCKS:
        eval_dir = HUMAN_ROOT / "outputs" / f"blind_{s0}_{s1}_round4_c90_kl2_nopause_s70000_exec60_hard"
        if not (eval_dir / "results.csv").is_file():
            cmd = [
                sys.executable,
                "-B",
                "-u",
                str(HUMAN_ROOT / "scripts" / "eval_and_report.py"),
                "--checkpoint", str(CKPT),
                "--eval-dir", str(eval_dir),
                "--round-name", "round4_c90_kl2_nopause_70k",
                "--step", "70000",
                "--phase", "blind",
                "--seeds", str(s0), str(s1),
                "--action-steps", "60",
                "--blend-steps", "0",
                "--batch-size", "32",
            ]
            subprocess.run(cmd, check=True)

        tag = f"blind_{s0}_{s1}_round4_s70000_exec60_hard"
        diag = diagnose_eval_dir(eval_dir, tag, REPORTS_DIR)

        with (eval_dir / "results.csv").open("r", encoding="utf-8", newline="") as f:
            r_rows = list(csv.DictReader(f))
        peaks = [float(r["peak_coverage"]) * 100.0 for r in r_rows]
        finals = [float(r["final_coverage"]) * 100.0 for r in r_rows]
        wins = sum(1 for r in r_rows if str(r["success"]).lower() == "true")
        total = len(r_rows)
        lo, hi = wilson_ci(wins, total)

        for m, cnt in diag["failure_sub_modes"].items():
            pooled_modes[m] += cnt
        for sd in diag["all_seeds"]:
            if sd["init_yaw_err_deg"] >= 90.0:
                pooled_large_yaw[1] += 1
                pooled_large_yaw[0] += int(sd["success"])
            else:
                pooled_small_yaw[1] += 1
                pooled_small_yaw[0] += int(sd["success"])

        block_summaries.append({
            "seeds": f"{s0}-{s1}",
            "wins": wins,
            "total": total,
            "rate_pct": round(100.0 * wins / total, 2),
            "wilson_lo_pct": round(100.0 * lo, 1),
            "wilson_hi_pct": round(100.0 * hi, 1),
            "mean_peak_cov_pct": round(float(np.mean(peaks)), 2),
            "mean_final_cov_pct": round(float(np.mean(finals)), 2),
            "failure_sub_modes": diag["failure_sub_modes"],
        })

    tot_wins = sum(b["wins"] for b in block_summaries)
    tot_eps = sum(b["total"] for b in block_summaries)
    p_lo, p_hi = wilson_ci(tot_wins, tot_eps)
    rates_arr = np.array([b["rate_pct"] for b in block_summaries], dtype=np.float64)
    peaks_arr = np.array([b["mean_peak_cov_pct"] for b in block_summaries], dtype=np.float64)
    finals_arr = np.array([b["mean_final_cov_pct"] for b in block_summaries], dtype=np.float64)

    agg = {
        "model": "round4_c90_kl2_nopause_70k @ 070000 (exec60_hard)",
        "n_blocks": len(block_summaries),
        "total_episodes": tot_eps,
        "total_wins": tot_wins,
        "pooled_success_rate_pct": round(100.0 * tot_wins / tot_eps, 2),
        "pooled_wilson_95_ci_pct": [round(100.0 * p_lo, 2), round(100.0 * p_hi, 2)],
        "block_rate_mean_pct": round(float(rates_arr.mean()), 2),
        "block_rate_std_pct": round(float(rates_arr.std(ddof=1)), 2),
        "block_rate_min_max_pct": [round(float(rates_arr.min()), 2), round(float(rates_arr.max()), 2)],
        "pooled_mean_peak_cov_pct": round(float(peaks_arr.mean()), 2),
        "pooled_mean_final_cov_pct": round(float(finals_arr.mean()), 2),
        "init_yaw_ge_90deg": f"{pooled_large_yaw[0]}/{pooled_large_yaw[1]} ({100.0*pooled_large_yaw[0]/max(1,pooled_large_yaw[1]):.1f}%)",
        "init_yaw_lt_90deg": f"{pooled_small_yaw[0]}/{pooled_small_yaw[1]} ({100.0*pooled_small_yaw[0]/max(1,pooled_small_yaw[1]):.1f}%)",
        "pooled_failure_sub_modes": dict(pooled_modes.most_common()),
        "blocks": block_summaries,
    }

    out_json = REPORTS_DIR / "multi_blind_r4_250eps.json"
    out_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Generate multi-block stability plot
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(block_summaries))
    lbls = [f"Seeds\n{b['seeds']}" for b in block_summaries]
    rs = [b["rate_pct"] for b in block_summaries]
    e_lo = [b["rate_pct"] - b["wilson_lo_pct"] for b in block_summaries]
    e_hi = [b["wilson_hi_pct"] - b["rate_pct"] for b in block_summaries]

    bars = ax.bar(x, rs, width=0.52, color="#1b7837", alpha=0.88, edgecolor="black", linewidth=0.7)
    ax.errorbar(x, rs, yerr=[e_lo, e_hi], fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4)
    mean_r = agg["pooled_success_rate_pct"]
    ax.axhline(mean_r, color="#08519c", linestyle="-", linewidth=2.0,
               label=f"250-Episode Pooled Mean: {mean_r:.2f}% ({tot_wins}/{tot_eps}, 95% CI [{agg['pooled_wilson_95_ci_pct'][0]:.1f}%, {agg['pooled_wilson_95_ci_pct'][1]:.1f}%])")
    ax.axhline(70.0, color="crimson", linestyle="--", linewidth=1.5, label="Acceptance Target (70.0%)")

    for rect, b, eh in zip(bars, block_summaries, e_hi):
        ax.annotate(
            f"{b['rate_pct']:.1f}%\n({b['wins']}/{b['total']})",
            (rect.get_x() + rect.get_width() / 2, b["rate_pct"] + eh),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Blind Test Success Rate (%)", fontsize=10)
    ax.set_title("Round 4 Champion (chunk=90, exec=60) Across 5 Independent 50-Episode Blind Sets (N=250)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "r4_multi_blind_250eps.png", dpi=220)
    plt.close(fig)

    # Refresh experiment_log.md
    with SUMMARY_CSV.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    info = json.loads((HUMAN_ROOT / "data" / "human_only_verified_v2" / "meta" / "info.json").read_text(encoding="utf-8"))
    write_experiment_log(
        all_rows,
        REPORTS_DIR,
        {"name": "human_only_verified_v2", "total_episodes": info["total_episodes"], "total_frames": info["total_frames"]},
    )

    print("\n=== 250-EPISODE MULTI-BLIND SUMMARY ===")
    print(json.dumps(agg, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
