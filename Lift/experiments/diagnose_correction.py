"""Replay the wide-placement ACT comparisons and classify observed failures."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from correction import ACTION_STEPS, DEFAULT_CHECKPOINT, make_scene, reset_scene, run_policy, state_hash
from infer import load_policy


ARMS = ("shared", "original", "augmented")
COHORT_ARMS = {"shared_fail": "shared", "original_fail": "original",
               "lost": "augmented", "rescued": "original"}
NEAR_XY_MM = 20
NEAR_Z_MM = 25
DISPLACED_MM = 15
STABLE_PAD_STEPS = 3


def read_eval(root):
    rows = {}
    for arm in ARMS:
        with (root / f"eval_{arm}_wide" / "episodes.csv").open(newline="", encoding="utf-8") as file:
            records = list(csv.DictReader(file))
        rows[arm] = {(int(row["seed"]), int(row["episode"])): row for row in records}
        if len(records) != 100 or len(rows[arm]) != len(records):
            raise ValueError(f"{arm}: expected 100 unique saved rollouts")
    if any(rows[arm].keys() != rows["shared"].keys() for arm in ARMS):
        raise ValueError("Saved evaluations must contain the same scenes")
    for case in rows["shared"]:
        if len({rows[arm][case]["initial_sha256"] for arm in ARMS}) != 1:
            raise ValueError(f"Saved initial states differ for {case}")
    return rows


def cohorts(rows):
    failures = {arm: {key for key, row in rows[arm].items() if not row["hold_step"]} for arm in ARMS}
    return {"shared_fail": failures["shared"], "original_fail": failures["original"],
            "lost": failures["augmented"] - failures["original"],
            "rescued": failures["original"] - failures["augmented"]}


def load_arm(root, arm):
    model = DEFAULT_CHECKPOINT if arm == "shared" else root / f"train_{arm}/checkpoints/000800/pretrained_model"
    policy = load_policy(model, "cuda")
    policy.config.n_action_steps = ACTION_STEPS
    return policy


def load_trace_observer(env, obs):
    start_xy = obs["cube_pos"][:2].copy()
    table_z = float(env.model.mujoco_arena.table_offset[2])
    gripper = env.robots[0].gripper
    if isinstance(gripper, dict):
        gripper = gripper["right"]
    geoms = gripper.important_geoms
    cube_geoms = env.cube.contact_geoms
    trace = []

    def observe(step, obs, action, reward, consecutive):
        cube = obs["cube_pos"]
        eef = obs["robot0_eef_pos"]
        xy_gap = float(np.linalg.norm((cube - eef)[:2]) * 1000)
        z_gap = float(abs(cube[2] - eef[2]) * 1000)
        contact_left = env.check_contact(geoms["left_finger"], cube_geoms)
        contact_right = env.check_contact(geoms["right_finger"], cube_geoms)
        pads = (env.check_contact(geoms["left_fingerpad"], cube_geoms)
                and env.check_contact(geoms["right_fingerpad"], cube_geoms))
        trace.append(dict(
            step=step, cube_x_mm=float(cube[0] * 1000), cube_y_mm=float(cube[1] * 1000),
            cube_above_table_mm=float((cube[2] - table_z) * 1000),
            cube_xy_shift_mm=float(np.linalg.norm(cube[:2] - start_xy) * 1000),
            eef_x_mm=float(eef[0] * 1000), eef_y_mm=float(eef[1] * 1000), eef_z_mm=float(eef[2] * 1000),
            eef_xy_gap_mm=xy_gap, eef_z_gap_mm=z_gap,
            near=int(xy_gap <= NEAR_XY_MM and z_gap <= NEAR_Z_MM),
            grasp_command=float(action[-1]), finger_gap_mm=float(np.ptp(obs["robot0_gripper_qpos"]) * 1000),
            left_contact=int(contact_left), right_contact=int(contact_right), both_pads=int(pads),
            above_height=int(reward > 0), hold_run_steps=consecutive,
        ))

    return trace, observe


def first_at(trace, condition):
    return next((row["step"] for row in trace if condition(row)), None)


def longest_run(trace, key):
    streak = longest = 0
    for row in trace:
        streak = streak + 1 if row[key] else 0
        longest = max(longest, streak)
    return longest


def classify(trace, result):
    first_contact = first_at(trace, lambda row: row["left_contact"] or row["right_contact"])
    first_pad = first_at(trace, lambda row: row["both_pads"])
    pad_streak = longest_run(trace, "both_pads")
    first_near = first_at(trace, lambda row: row["near"])
    near_close = first_at(trace, lambda row: row["near"] and row["grasp_command"] > 0)
    shift_after_contact = first_at(
        trace, lambda row: first_contact is not None and row["step"] >= first_contact
        and row["cube_xy_shift_mm"] >= DISPLACED_MM
    )
    first_lift = result["first_lift_step"]
    below_after_lift = first_at(
        trace, lambda row: first_lift is not None and row["step"] > first_lift and not row["above_height"]
    )

    if result["hold_step"] is not None:
        category = "held"
    elif first_lift is not None:
        category = "lift_lost_height" if below_after_lift else "lift_too_late"
    elif pad_streak >= STABLE_PAD_STEPS:
        category = "bilateral_without_lift"
    elif shift_after_contact is not None:
        category = "contact_displaced_cube"
    elif first_contact is not None:
        category = "contact_without_stable_grasp"
    elif near_close is not None:
        category = "closed_near_no_contact"
    elif first_near is not None:
        category = "near_without_close"
    else:
        category = "outside_grasp_neighborhood"

    return dict(category=category, first_near_step=first_near, first_near_close_step=near_close,
                first_finger_contact_step=first_contact, first_both_pads_step=first_pad,
                max_both_pads_steps=pad_streak, first_contact_shift_15mm_step=shift_after_contact,
                first_below_after_lift_step=below_after_lift,
                min_eef_xy_gap_mm=min(row["eef_xy_gap_mm"] for row in trace),
                max_cube_xy_shift_mm=max(row["cube_xy_shift_mm"] for row in trace), **result)


def verify_rollout(saved, env, result=None):
    if result is None:
        if state_hash(env) != saved["initial_sha256"]:
            raise RuntimeError(f"Initial state mismatch for {saved['seed']}/{saved['episode']}")
        return
    for key in ("first_lift_step", "hold_step", "longest_hold_steps"):
        value = int(saved[key]) if saved[key] else None
        if result[key] != value:
            raise RuntimeError(f"{saved['seed']}/{saved['episode']} {key}: expected {value}, got {result[key]}")
    if not np.isclose(result["max_cube_z"], float(saved["max_cube_z"]), atol=0.000001, rtol=0):
        raise RuntimeError(f"{saved['seed']}/{saved['episode']}: cube peak height changed")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnose(root, output, runs):
    rows = read_eval(root)
    groups = cohorts(rows)
    requested = set.union(*groups.values())
    output.mkdir(parents=True, exist_ok=False)
    traces = output / "traces"
    traces.mkdir()
    results = {}
    for arm in runs:
        policy = load_arm(root, arm)
        for seed in sorted({seed for seed, _ in requested}):
            env = make_scene(seed)
            latest = max(episode for current_seed, episode in requested if current_seed == seed)
            try:
                for episode in range(1, latest + 1):
                    obs = reset_scene(env, seed, episode, wide=True)
                    saved = rows[arm][seed, episode]
                    verify_rollout(saved, env)
                    if (seed, episode) not in requested:
                        continue
                    trace, callback = load_trace_observer(env, obs)
                    result, _, _ = run_policy(env, policy, obs, observe=callback)
                    verify_rollout(saved, env, result)
                    file = traces / f"{arm}_{seed}_{episode:02}.csv"
                    write_csv(file, trace)
                    result_row = dict(arm=arm, seed=seed, episode=episode, initial_sha256=saved["initial_sha256"],
                                      initial_x=saved["initial_x"], initial_y=saved["initial_y"],
                                      trace=f"traces/{file.name}", **classify(trace, result))
                    results[arm, (seed, episode)] = result_row
                    print(f"{arm} {seed}/{episode}: {result_row['category']}", flush=True)
            finally:
                env.close()
        del policy

    write_csv(output / "rollouts.csv", list(results.values()))
    if set(runs) == set(ARMS):
        cohort_rows = []
        for group, cases in groups.items():
            for case in sorted(cases):
                failed = results[COHORT_ARMS[group], case]
                recovered = results["augmented", case] if group == "rescued" else None
                cohort_rows.append(dict(cohort=group, **failed,
                                        augmented_hold_step=recovered["hold_step"] if recovered else None))
        write_csv(output / "cases.csv", cohort_rows)
        counts = {group: dict(Counter(row["category"] for row in cohort_rows if row["cohort"] == group))
                  for group in groups}
        summary = dict(unique_scenes=len(requested), reproduced_rollouts=len(results), category_counts=counts,
                       near_xy_mm=NEAR_XY_MM, near_z_mm=NEAR_Z_MM, displaced_mm=DISPLACED_MM,
                       stable_pad_steps=STABLE_PAD_STEPS)
        (output / "diagnosis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    diagnose(args.result_directory.resolve(), args.output.resolve(), tuple(dict.fromkeys(args.arms)))


if __name__ == "__main__":
    main()
