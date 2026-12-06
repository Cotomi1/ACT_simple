"""Deep geometric & kinematic diagnostics on rollout traces (traces/seed_*.csv).
Implements Agentic Data Curation (arXiv:2612.06252) style quantitative comparison
between successful and failed rollouts, decomposing failure modes into actionable physics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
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

TARGET_X = 0.50
TARGET_Y = 0.00
TARGET_YAW = math.pi / 4.0  # 0.7853981634 rad (45 deg)
WS_X = (0.30, 0.72)
WS_Y = (-0.25, 0.25)

HUMAN_ROOT = Path(__file__).resolve().parents[1]


def wrap_rad(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def analyze_single_trace(trace_csv: Path, result_row: dict) -> dict:
    with trace_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    n = len(rows)
    time_s = np.array([float(r["time_s"]) for r in rows])
    chunk_start = np.array([float(r["chunk_start"]) > 0.5 for r in rows])
    pol_xy = np.column_stack([[float(r["policy_x_m"]) for r in rows], [float(r["policy_y_m"]) for r in rows]])
    set_xy = np.column_stack([[float(r["setpoint_x_m"]) for r in rows], [float(r["setpoint_y_m"]) for r in rows]])
    tip_xy = np.column_stack([[float(r["tip_x_m"]) for r in rows], [float(r["tip_y_m"]) for r in rows]])
    blk_xy = np.column_stack([[float(r["block_x_m"]) for r in rows], [float(r["block_y_m"]) for r in rows]])
    blk_yaw = np.array([float(r["block_yaw_rad"]) for r in rows])
    cov = np.array([float(r["coverage"]) for r in rows])
    contact = np.array([float(r["stick_t_contact"]) > 0.5 for r in rows])

    target_xy = np.array([TARGET_X, TARGET_Y])
    pos_err_mm = np.linalg.norm(blk_xy - target_xy, axis=1) * 1000.0
    yaw_err_deg = np.abs(np.degrees(wrap_rad(blk_yaw - TARGET_YAW)))

    init_pos_err_mm = float(pos_err_mm[0])
    init_yaw_err_deg = float(yaw_err_deg[0])
    init_signed_yaw_deg = float(np.degrees(wrap_rad(blk_yaw[0] - TARGET_YAW)))
    init_quadrant = (
        ("far" if blk_xy[0, 0] >= TARGET_X else "near")
        + "_"
        + ("left" if blk_xy[0, 1] >= TARGET_Y else "right")
    )

    peak_idx = int(np.argmax(cov))
    peak_cov = float(cov[peak_idx])
    final_cov = float(cov[-1])
    peak_pos_err_mm = float(pos_err_mm[peak_idx])
    peak_yaw_err_deg = float(yaw_err_deg[peak_idx])
    final_pos_err_mm = float(pos_err_mm[-1])
    final_yaw_err_deg = float(yaw_err_deg[-1])

    # Check human single-strategy signature: yaw error when block first enters within 60mm of target
    near_60 = np.flatnonzero(pos_err_mm <= 60.0)
    yaw_at_60mm_deg = float(yaw_err_deg[near_60[0]]) if len(near_60) else None

    # Contact episodes & transitions
    c_runs = np.flatnonzero(np.diff(np.r_[False, contact, False]))
    n_contact_segments = int(len(c_runs) // 2)
    first_contact_idx = int(c_runs[0]) if len(c_runs) else None

    # Policy stall detection after t=0 (while coverage < 0.90):
    # stick barely moving (<0.4mm/step) and policy target close to current tip (<2.5mm)
    dtip = np.linalg.norm(np.diff(tip_xy, axis=0, prepend=tip_xy[:1]), axis=1) * 1000.0
    pol_gap = np.linalg.norm(pol_xy - tip_xy, axis=1) * 1000.0
    stall_mask = (dtip < 0.4) & (pol_gap < 2.5) & (cov < 0.90)
    stall_mask[:5] = False
    s_runs = np.flatnonzero(np.diff(np.r_[False, stall_mask, False]))
    stall_lengths = s_runs[1::2] - s_runs[::2]
    stall_ge_15f_frames = int(stall_lengths[stall_lengths >= 15].sum()) if len(stall_lengths) else 0
    max_stall_s = float(stall_lengths.max() / 50.0) if len(stall_lengths) else 0.0

    # Post-contact chunk boundary jump (mm)
    if n > 1:
        pol_jumps = np.linalg.norm(np.diff(pol_xy, axis=0), axis=1) * 1000.0
        b_mask = chunk_start[1:]
        post_b_mask = b_mask.copy()
        if first_contact_idx is not None and first_contact_idx > 0:
            post_b_mask[: first_contact_idx - 1] = False
        post_boundary_p95_mm = float(np.percentile(pol_jumps[post_b_mask], 95)) if post_b_mask.any() else 0.0
    else:
        post_boundary_p95_mm = 0.0

    # Coverage drop/reversal count (how many times coverage drops by >5 pp from running max)
    running_max = np.maximum.accumulate(cov)
    drawdown = running_max - cov
    max_drawdown_pct = float(drawdown.max() * 100.0)

    # Workspace boundary proximity of block
    near_ws_edge = bool(
        (blk_xy[:, 0].min() <= WS_X[0] + 0.035)
        or (blk_xy[:, 0].max() >= WS_X[1] - 0.035)
        or (blk_xy[:, 1].min() <= WS_Y[0] + 0.035)
        or (blk_xy[:, 1].max() >= WS_Y[1] - 0.035)
    )

    success = str(result_row["success"]).lower() == "true"

    # Fine-grained physical failure sub-type
    if success:
        sub_mode = "success"
    elif first_contact_idx is None:
        sub_mode = "no_contact"
    elif int(contact.sum()) < 10:
        sub_mode = "brief_graze_lost_contact"
    elif peak_cov >= 0.90 and final_cov >= 0.85:
        sub_mode = "goal_reached_insufficient_hold_time"
    elif peak_cov >= 0.85 and (peak_cov - final_cov) >= 0.08:
        sub_mode = "overshoot_pushed_off_goal"
    elif stall_ge_15f_frames >= 150:  # >= 3.0s cumulative stall
        sub_mode = "policy_stalled_hesitation"
    elif peak_cov >= 0.70 and final_pos_err_mm <= 15.0 and final_yaw_err_deg > 7.0:
        sub_mode = "near_goal_yaw_misaligned"
    elif peak_cov >= 0.70 and final_yaw_err_deg <= 8.0 and final_pos_err_mm > 8.0:
        sub_mode = "near_goal_translation_shortfall"
    elif peak_cov >= 0.70:
        sub_mode = "near_goal_coupled_pose_residual"
    elif max_drawdown_pct >= 20.0:
        sub_mode = "pushed_away_after_partial_align"
    elif final_yaw_err_deg > 45.0:
        sub_mode = "failed_outer_yaw_alignment"
    else:
        sub_mode = "mid_push_stalled_far_from_goal"

    return {
        "seed": int(result_row["seed"]),
        "success": success,
        "sub_mode": sub_mode,
        "steps": n,
        "duration_s": round(float(time_s[-1]), 2),
        "peak_cov_pct": round(peak_cov * 100.0, 2),
        "final_cov_pct": round(final_cov * 100.0, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "init_pos_err_mm": round(init_pos_err_mm, 1),
        "init_yaw_err_deg": round(init_yaw_err_deg, 1),
        "init_signed_yaw_deg": round(init_signed_yaw_deg, 1),
        "init_quadrant": init_quadrant,
        "yaw_at_60mm_deg": round(yaw_at_60mm_deg, 1) if yaw_at_60mm_deg is not None else None,
        "peak_pos_err_mm": round(peak_pos_err_mm, 1),
        "peak_yaw_err_deg": round(peak_yaw_err_deg, 1),
        "final_pos_err_mm": round(final_pos_err_mm, 1),
        "final_yaw_err_deg": round(final_yaw_err_deg, 1),
        "n_contact_segments": n_contact_segments,
        "contact_steps": int(contact.sum()),
        "stall_ge_15f_frames": stall_ge_15f_frames,
        "max_stall_s": round(max_stall_s, 2),
        "post_boundary_p95_mm": round(post_boundary_p95_mm, 2),
        "near_ws_edge": near_ws_edge,
    }


def diagnose_eval_dir(eval_dir: Path, tag: str, out_reports_dir: Path | None = None) -> dict:
    results_csv = eval_dir / "results.csv"
    traces_dir = eval_dir / "traces"
    if not results_csv.is_file() or not traces_dir.is_dir():
        raise FileNotFoundError(f"Missing results.csv or traces/ in {eval_dir}")

    with results_csv.open("r", encoding="utf-8", newline="") as f:
        res_rows = list(csv.DictReader(f))

    per_seed = []
    for r in res_rows:
        t_path = traces_dir / f"seed_{r['seed']}.csv"
        per_seed.append(analyze_single_trace(t_path, r))

    succ = [x for x in per_seed if x["success"]]
    fail = [x for x in per_seed if not x["success"]]
    mode_counts = Counter(x["sub_mode"] for x in fail)

    # Quadrant & initial yaw breakdown
    quad_stats = {}
    for q in sorted({x["init_quadrant"] for x in per_seed}):
        sub = [x for x in per_seed if x["init_quadrant"] == q]
        quad_stats[q] = {
            "wins": sum(1 for x in sub if x["success"]),
            "total": len(sub),
            "rate_pct": round(100.0 * sum(1 for x in sub if x["success"]) / len(sub), 1),
        }

    large_yaw = [x for x in per_seed if x["init_yaw_err_deg"] >= 90.0]
    small_yaw = [x for x in per_seed if x["init_yaw_err_deg"] < 90.0]

    def _mean(items, k):
        vals = [x[k] for x in items if x[k] is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    summary = {
        "tag": tag,
        "eval_dir": str(eval_dir),
        "wins": len(succ),
        "total": len(per_seed),
        "success_rate_pct": round(100.0 * len(succ) / max(1, len(per_seed)), 1),
        "failure_sub_modes": dict(mode_counts.most_common()),
        "init_yaw_ge_90deg_success": f"{sum(x['success'] for x in large_yaw)}/{len(large_yaw)} "
        f"({100.0 * sum(x['success'] for x in large_yaw) / max(1, len(large_yaw)):.1f}%)",
        "init_yaw_lt_90deg_success": f"{sum(x['success'] for x in small_yaw)}/{len(small_yaw)} "
        f"({100.0 * sum(x['success'] for x in small_yaw) / max(1, len(small_yaw)):.1f}%)",
        "quadrant_breakdown": quad_stats,
        "success_vs_failure_means": {
            "succ_mean_duration_s": _mean(succ, "duration_s"),
            "succ_mean_yaw_at_60mm_deg": _mean(succ, "yaw_at_60mm_deg"),
            "fail_mean_yaw_at_60mm_deg": _mean(fail, "yaw_at_60mm_deg"),
            "succ_mean_contact_segments": _mean(succ, "n_contact_segments"),
            "fail_mean_contact_segments": _mean(fail, "n_contact_segments"),
            "succ_mean_stall_frames": _mean(succ, "stall_ge_15f_frames"),
            "fail_mean_stall_frames": _mean(fail, "stall_ge_15f_frames"),
            "succ_post_boundary_p95_mm": _mean(succ, "post_boundary_p95_mm"),
            "fail_post_boundary_p95_mm": _mean(fail, "post_boundary_p95_mm"),
            "fail_mean_final_pos_err_mm": _mean(fail, "final_pos_err_mm"),
            "fail_mean_final_yaw_err_deg": _mean(fail, "final_yaw_err_deg"),
            "fail_mean_max_drawdown_pct": _mean(fail, "max_drawdown_pct"),
        },
        "failed_seeds_detail": fail,
        "all_seeds": per_seed,
    }

    if out_reports_dir is not None:
        diag_dir = out_reports_dir / "trace_diagnostics"
        fig_dir = out_reports_dir / "figures"
        diag_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

        (diag_dir / f"{tag}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # Markdown report
        md = [
            f"# Deep Trace Diagnosis: `{tag}`",
            "",
            f"- **评估目录**: `{eval_dir}`",
            f"- **总体成绩**: **{summary['wins']}/{summary['total']} ({summary['success_rate_pct']}%)**",
            f"- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `{summary['init_yaw_ge_90deg_success']}` vs 小角度差 (`< 90°`): `{summary['init_yaw_lt_90deg_success']}`",
            f"- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `{summary['success_vs_failure_means']['succ_mean_yaw_at_60mm_deg']}°` vs 失败局 `{summary['success_vs_failure_means']['fail_mean_yaw_at_60mm_deg']}°`",
            f"- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `{summary['success_vs_failure_means']['succ_mean_stall_frames']}` 帧 vs 失败局 `{summary['success_vs_failure_means']['fail_mean_stall_frames']}` 帧",
            f"- **接触后换块跳变 P95 均值**: 成功局 `{summary['success_vs_failure_means']['succ_post_boundary_p95_mm']} mm` vs 失败局 `{summary['success_vs_failure_means']['fail_post_boundary_p95_mm']} mm`",
            "",
            "## 1. 失败局细粒度物理机制拆解",
            "",
            "| 失败物理子类型 | 局数 | 对应种子 |",
            "| :--- | ---: | :--- |",
        ]
        for mode, cnt in mode_counts.most_common():
            seeds_str = ", ".join(str(x["seed"]) for x in fail if x["sub_mode"] == mode)
            md.append(f"| `{mode}` | {cnt} | `{seeds_str}` |")

        md.extend([
            "",
            "## 2. 逐失败种子几何与运动学明细",
            "",
            "| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |",
            "| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |",
        ])
        for x in fail:
            y60 = f"{x['yaw_at_60mm_deg']}°" if x["yaw_at_60mm_deg"] is not None else "未进圈"
            md.append(
                f"| {x['seed']} | `{x['sub_mode']}` | {x['init_pos_err_mm']}mm / {x['init_yaw_err_deg']}° ({x['init_quadrant']}) | "
                f"{y60} | {x['peak_cov_pct']}% → {x['final_cov_pct']}% | "
                f"{x['final_pos_err_mm']}mm / {x['final_yaw_err_deg']}° | {x['n_contact_segments']} | "
                f"{x['stall_ge_15f_frames']} | {x['max_drawdown_pct']}% |"
            )

        (diag_dir / f"{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

        # Diagnostic scatter figure (2 subplots)
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

        for is_ok, label, color, marker in [(True, "Success", "#2ca02c", "o"), (False, "Failure", "#d62728", "X")]:
            pts = [x for x in per_seed if x["success"] == is_ok]
            if pts:
                axes[0].scatter(
                    [x["init_yaw_err_deg"] for x in pts],
                    [x["final_cov_pct"] for x in pts],
                    c=color,
                    marker=marker,
                    s=65,
                    alpha=0.85,
                    label=label,
                )
                axes[1].scatter(
                    [x["final_pos_err_mm"] for x in pts],
                    [x["final_yaw_err_deg"] for x in pts],
                    c=color,
                    marker=marker,
                    s=65,
                    alpha=0.85,
                    label=label,
                )

        axes[0].axhline(90.0, color="gray", linestyle="--", linewidth=1.2)
        axes[0].axvline(90.0, color="steelblue", linestyle=":", linewidth=1.2)
        axes[0].set_xlabel("Initial |Yaw Error| (deg)")
        axes[0].set_ylabel("Final Coverage (%)")
        axes[0].set_title(f"{tag}: Initial Yaw Error vs Final Coverage")
        axes[0].legend()

        axes[1].axvline(10.0, color="gray", linestyle="--", linewidth=1.0)
        axes[1].axhline(8.0, color="gray", linestyle="--", linewidth=1.0)
        axes[1].set_xlabel("Final Position Error (mm)")
        axes[1].set_ylabel("Final |Yaw Error| (deg)")
        axes[1].set_title(f"{tag}: Final Pose Residuals")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(fig_dir / f"trace_diag_{tag}.png", dpi=160)
        plt.close(fig)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--reports-dir", type=Path, default=HUMAN_ROOT / "reports")
    args = parser.parse_args()

    res = diagnose_eval_dir(args.eval_dir.resolve(), args.tag, args.reports_dir.resolve())
    print(f"=== Deep Trace Diagnosis [{args.tag}] ===")
    print(f"Score: {res['wins']}/{res['total']} ({res['success_rate_pct']}%)")
    print(f"Init |dyaw| >= 90 deg: {res['init_yaw_ge_90deg_success']} | < 90 deg: {res['init_yaw_lt_90deg_success']}")
    print("Failure sub-modes:", json.dumps(res["failure_sub_modes"], ensure_ascii=False))
    print("Means:", json.dumps(res["success_vs_failure_means"], ensure_ascii=False))


if __name__ == "__main__":
    main()
