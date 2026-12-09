"""Evaluate a Push-T ACT checkpoint across consecutive seeds and save the rollout traces."""

import argparse
import csv
from functools import partial
import math
from pathlib import Path

import numpy as np

from environment import CAMERA, PANDA_EXAMPLE, PANDA_SOURCE, make_environment, policy_observation, use_source
from infer import TRACE_COLUMNS, add_chunk_arguments, checkpoint_metadata, load_policy, run_policy, write_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="ACT pretrained_model directory")
    parser.add_argument("--output", type=Path, required=True, help="New evaluation directory")
    parser.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE)
    parser.add_argument("--episode", type=Path, default=PANDA_EXAMPLE, help="HDF5 with the scene settings")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fps", type=int, help="Training frequency for checkpoints without pusht.json")
    add_chunk_arguments(parser)
    parser.add_argument("--steps", type=int, help="Maximum policy steps (default: 40 seconds)")
    args = parser.parse_args()
    first, last = args.seeds
    if not 0 <= first <= last or (args.steps is not None and args.steps < 1):
        parser.error("Expected 0 <= FIRST <= LAST and a positive step limit")
    if args.output.exists():
        parser.error(f"Choose a new evaluation directory: {args.output}")

    use_source(args.source)
    from pusht.recorder import load_episode

    metadata = checkpoint_metadata(args.checkpoint, args.fps)
    fps, camera = metadata["fps"], metadata.get("camera", CAMERA)
    policy = load_policy(args.checkpoint, args.device, args.action_steps,
                         temporal_ensemble_coeff=args.temporal_ensemble_coeff)
    env, renderer = make_environment(load_episode(args.episode), camera=camera,
                                     camera_config=metadata.get("camera_config"))
    capture = partial(policy_observation, env, renderer, camera=camera)
    settings = {
        "fps": fps,
        "prediction_steps": policy.config.chunk_size,
        "action_steps": policy.config.n_action_steps,
        "chunk_blend_steps": args.chunk_blend_steps,
        "chunk_blend_curve": args.chunk_blend_curve if args.chunk_blend_steps else "none",
        "temporal_ensemble_coeff": policy.config.temporal_ensemble_coeff,
        "chunk_ensemble_coeff": args.chunk_ensemble_coeff,
        "chunk_anchor_steps": args.chunk_anchor_steps,
    }
    results = []
    try:
        for seed in range(first, last + 1):
            trace = []
            obs, peak = run_policy(env, policy, seed, args.steps or 40 * fps, capture, fps=fps,
                                   blend_steps=args.chunk_blend_steps, blend_curve=args.chunk_blend_curve,
                                   chunk_ensemble_coeff=args.chunk_ensemble_coeff, anchor_steps=args.chunk_anchor_steps,
                                   trace_rows=trace)
            write_trace(args.output / "traces" / f"seed_{seed}.csv", trace)
            results.append({"seed": seed, "success": obs["success"], "end_seconds": trace[-1][1],
                            "peak_coverage": peak,
                            "final_coverage": obs["coverage"], **settings,
                            **trace_metrics(trace, env.success_cov, env.control_dt)})
            print(f"Seed {seed}: success {obs['success']}, peak {peak:.1%}, final {obs['coverage']:.1%}", flush=True)
    finally:
        renderer.close()

    with (args.output / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    wins, count = sum(row["success"] for row in results), len(results)
    p = wins / count
    z = 1.96
    denom = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * count)) / count) / denom
    print(f"{wins}/{count} ({p:.1%}), Wilson 95% [{center-half:.1%}, {center+half:.1%}]")


def trace_metrics(rows, success_coverage, control_dt):
    columns = dict(zip(TRACE_COLUMNS, np.asarray(rows).T, strict=True))
    contact = columns["stick_t_contact"].astype(bool)
    above = columns["coverage"] >= success_coverage
    runs = np.flatnonzero(np.diff(np.r_[False, above, False]))
    contacts = np.flatnonzero(contact)
    stable = np.flatnonzero(contact[:-2] & contact[1:-1] & contact[2:])
    stop = int(contacts[0]) if contacts.size else len(rows)
    boundaries = columns["chunk_start"][1:].astype(bool)
    starts = boundaries[:max(0, stop - 1)]
    targets = np.column_stack([columns["policy_x_m"][:stop], columns["policy_y_m"][:stop]])
    jumps = np.linalg.norm(np.diff(targets, axis=0), axis=1) * 1000
    setpoints = np.column_stack([columns["setpoint_x_m"], columns["setpoint_y_m"]])
    setpoint_jumps = np.linalg.norm(np.diff(setpoints, axis=0), axis=1) * 1000
    tips = np.column_stack([columns["tip_x_m"][:stop], columns["tip_y_m"][:stop]])
    tip_d2 = np.linalg.norm(np.diff(tips, n=2, axis=0), axis=1) * 1000
    return {
        "first_contact_s": columns["time_s"][contacts[0]] if contacts.size else None,
        "first_sustained_contact_s": columns["time_s"][stable[0]] if stable.size else None,
        "contact_steps": int(contact.sum()),
        "pre_contact_within_chunk_p95_mm": percentile95(jumps[~starts]),
        "pre_contact_boundary_p95_mm": percentile95(jumps[starts]),
        "pre_contact_setpoint_boundary_p95_mm": percentile95(setpoint_jumps[:len(starts)][starts]),
        "pre_contact_tip_d2_p95_mm": percentile95(tip_d2),
        "setpoint_boundary_p95_mm": percentile95(setpoint_jumps[boundaries]),
        "longest_goal_hold_s": (runs[1::2] - runs[::2]).max() * control_dt if runs.size else 0.0,
    }


def percentile95(values):
    return float(np.percentile(values, 95)) if values.size else None


if __name__ == "__main__":
    main()
