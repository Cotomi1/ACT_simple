"""Batch-evaluate checkpoints of a training round on dev 2201-2230 (standard + wide action_steps sweep)
and run deep trace diagnostics on the top configurations."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

HUMAN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUMAN_ROOT / "scripts"))

from deep_trace_diagnose import diagnose_eval_dir  # noqa: E402
from eval_and_report import (  # noqa: E402
    REPORTS_DIR,
    SUMMARY_CSV,
    append_summary_row,
    generate_figures,
    run_evaluation,
    sha256_file,
    write_experiment_log,
)


def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    found = []
    for d in sorted(ckpt_root.iterdir()):
        pm = d / "pretrained_model"
        if d.is_dir() and d.name.isdigit() and (pm / "model.safetensors").is_file():
            found.append((int(d.name), pm))
    return sorted(found, key=lambda x: x[0])


def eval_one(
    round_name: str,
    run_dir: Path,
    step: int,
    ckpt_dir: Path,
    action_steps: int,
    blend_steps: int,
    blend_curve: str,
    batch_size: int,
    dataset_info: dict | None,
    seeds: tuple[int, int] = (2201, 2230),
    phase: str = "dev",
) -> dict:
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    chunk_size = int(cfg["chunk_size"])
    if action_steps > chunk_size:
        raise ValueError(f"action_steps {action_steps} > chunk_size {chunk_size}")

    eval_tag = f"exec{action_steps}" + (f"_{blend_curve}{blend_steps}" if blend_steps > 0 else "_hard")
    if phase == "dev":
        eval_dir = run_dir / f"eval_dev_{step:06d}_{eval_tag}"
    else:
        eval_dir = HUMAN_ROOT / "outputs" / f"blind_{seeds[0]}_{seeds[1]}_{round_name}_s{step}_{eval_tag}"

    print(f"\n>>> Evaluating {round_name} @{step} [{eval_tag}] seeds={seeds[0]}-{seeds[1]} ...", flush=True)
    metrics, elapsed, cmd_str = run_evaluation(
        ckpt_dir,
        eval_dir,
        seeds[0],
        seeds[1],
        action_steps=action_steps,
        blend_steps=blend_steps,
        blend_curve=blend_curve,
    )
    sha = sha256_file(ckpt_dir / "model.safetensors")[:12]
    rec = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "round_name": round_name,
        "phase": phase,
        "checkpoint_step": step,
        "eval_tag": eval_tag,
        "seeds": f"{seeds[0]}-{seeds[1]}",
        "chunk_size": chunk_size,
        "action_steps": action_steps,
        "blend_steps": blend_steps,
        "blend_curve": blend_curve if blend_steps > 0 else "none",
        "lr": cfg.get("optimizer_lr", ""),
        "kl_weight": cfg.get("kl_weight", ""),
        "batch_size": batch_size,
        "vision_backbone": cfg.get("vision_backbone", "resnet18"),
        "elapsed_s": round(elapsed, 1),
        "model_sha256_12": sha,
        "checkpoint_path": str(ckpt_dir),
        "eval_dir": str(eval_dir),
        "command": cmd_str,
        **{k: v for k, v in metrics.items() if k != "rows"},
    }
    all_rows = append_summary_row(SUMMARY_CSV, rec)
    generate_figures(all_rows, REPORTS_DIR / "figures")
    write_experiment_log(all_rows, REPORTS_DIR, dataset_info)
    print(
        f"    Result: {rec['wins']}/{rec['total']} ({rec['success_rate_pct']}%), "
        f"peak={rec['mean_peak_cov_pct']}%, final={rec['mean_final_cov_pct']}%",
        flush=True,
    )
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to ACT_simple repository")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--round-name", type=str, required=True)
    parser.add_argument("--min-step", type=int, default=35000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--primary-exec", type=int, default=40)
    parser.add_argument("--wide-sweep", action="store_true", default=True)
    parser.add_argument("--dataset", type=Path, default=HUMAN_ROOT / "data" / "human_only_verified_v2")
    args = parser.parse_args()

    if args.repo_root is not None:
        os.environ["PUSHT_REPO_ROOT"] = str(args.repo_root.resolve())

    run_dir = args.run_dir.resolve()
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        raise RuntimeError(f"No checkpoints found in {run_dir}")

    ds_info = None
    info_p = args.dataset.resolve() / "meta" / "info.json"
    if info_p.is_file():
        inf = json.loads(info_p.read_text(encoding="utf-8"))
        ds_info = {
            "name": args.dataset.resolve().name,
            "total_episodes": inf["total_episodes"],
            "total_frames": inf["total_frames"],
        }

    sel_ckpts = [(s, p) for s, p in ckpts if s >= args.min_step]
    if not sel_ckpts:
        sel_ckpts = ckpts

    first_cfg = json.loads((sel_ckpts[0][1] / "config.json").read_text(encoding="utf-8"))
    chunk_size = int(first_cfg["chunk_size"])
    primary_exec = min(args.primary_exec, chunk_size)

    all_recs = []
    screen_recs = []
    for step, ckpt_dir in sel_ckpts:
        r_hard = eval_one(args.round_name, run_dir, step, ckpt_dir, primary_exec, 0, "linear", args.batch_size, ds_info)
        screen_recs.append(r_hard)
        all_recs.append(r_hard)
        if chunk_size >= primary_exec + 5:
            r_cos = eval_one(args.round_name, run_dir, step, ckpt_dir, primary_exec, 5, "cosine", args.batch_size, ds_info)
            screen_recs.append(r_cos)
            all_recs.append(r_cos)

    # Pick top-2 distinct checkpoint steps
    seen_steps: set[int] = set()
    top2 = []
    for rec in sorted(
        screen_recs,
        key=lambda r: (int(r["wins"]), float(r["mean_final_cov_pct"]), float(r["mean_peak_cov_pct"])),
        reverse=True,
    ):
        st = int(rec["checkpoint_step"])
        if st not in seen_steps:
            seen_steps.add(st)
            top2.append(rec)
        if len(top2) == 2:
            break

    # Standard required comparisons on top-2 checkpoints: exec35_hard & exec35_cosine5 ( plus exec40_hard if primary != 40 )
    for idx, top in enumerate(top2):
        step = int(top["checkpoint_step"])
        ckpt_dir = Path(top["checkpoint_path"])
        if primary_exec != 40 and chunk_size >= 40:
            all_recs.append(eval_one(args.round_name, run_dir, step, ckpt_dir, 40, 0, "linear", args.batch_size, ds_info))
        if primary_exec != 35 and chunk_size >= 35:
            all_recs.append(eval_one(args.round_name, run_dir, step, ckpt_dir, 35, 0, "linear", args.batch_size, ds_info))
        if chunk_size >= 40:
            all_recs.append(eval_one(args.round_name, run_dir, step, ckpt_dir, 35, 5, "cosine", args.batch_size, ds_info))

    # Wide execution window sweep on the #1 checkpoint (both short reactive windows & longer strokes)
    best_so_far = max(
        all_recs,
        key=lambda r: (int(r["wins"]), float(r["mean_final_cov_pct"]), float(r["mean_peak_cov_pct"])),
    )
    best_step = int(best_so_far["checkpoint_step"])
    best_ckpt = Path(best_so_far["checkpoint_path"])

    if args.wide_sweep:
        tested_hard = {
            int(r["action_steps"])
            for r in all_recs
            if int(r["checkpoint_step"]) == best_step and int(r["blend_steps"]) == 0
        }
        sweep_candidates = [15, 20, 25, 35, 40, 50]
        if chunk_size >= 80:
            sweep_candidates.append(60)
        for a_step in sweep_candidates:
            if a_step <= chunk_size and a_step not in tested_hard:
                all_recs.append(
                    eval_one(args.round_name, run_dir, best_step, best_ckpt, a_step, 0, "linear", args.batch_size, ds_info)
                )
        # Also test cosine5 blend on exec50 if chunk_size >= 55
        if chunk_size >= 55:
            all_recs.append(
                eval_one(args.round_name, run_dir, best_step, best_ckpt, 50, 5, "cosine", args.batch_size, ds_info)
            )

    overall_best = max(
        all_recs,
        key=lambda r: (int(r["wins"]), float(r["mean_final_cov_pct"]), float(r["mean_peak_cov_pct"])),
    )
    print(
        f"\n=== ROUND BEST [{args.round_name}] ===\n"
        f"step={overall_best['checkpoint_step']}, tag={overall_best['eval_tag']} -> "
        f"{overall_best['wins']}/30 ({overall_best['success_rate_pct']}%), "
        f"final_cov={overall_best['mean_final_cov_pct']}%",
        flush=True,
    )

    # Run deep trace diagnosis on the overall best eval of this round
    diag_tag = f"{args.round_name}_s{overall_best['checkpoint_step']}_{overall_best['eval_tag']}"
    diag = diagnose_eval_dir(Path(overall_best["eval_dir"]), diag_tag, REPORTS_DIR)
    print(f"\n=== DEEP TRACE DIAGNOSIS [{diag_tag}] ===")
    print("Failure sub-modes:", json.dumps(diag["failure_sub_modes"], ensure_ascii=False))
    print("Means:", json.dumps(diag["success_vs_failure_means"], ensure_ascii=False))


if __name__ == "__main__":
    main()
