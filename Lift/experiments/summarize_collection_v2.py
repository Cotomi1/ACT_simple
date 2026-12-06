"""Validate quadrant quotas and summarize actual expert motion."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from calibrate_correction import speed_stats
from correction_v2 import QUADRANTS


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(root):
    protocol = json.loads(Path(__file__).with_name("correction_v2_protocol.json").read_text())
    human = json.loads((root / "human_speed.json").read_text())["phase_statistics"]
    rows_by_scene = {}
    telemetry = []
    seen_test_design = set(protocol["test_normal"]["seeds"] + protocol["test_wide"]["seeds"])
    for directory in sorted(root.glob("development_wide_*")):
        if not directory.is_dir():
            continue
        for row in rows(directory / "episodes.csv"):
            key = int(row["seed"]), int(row["episode"])
            if key in rows_by_scene or key[0] in seen_test_design:
                raise ValueError(f"Duplicate or test scene in collection: {key}")
            rows_by_scene[key] = row
        telemetry.extend(rows(directory / "expert_speed.csv"))
    accepted = {key: row for key, row in rows_by_scene.items() if row["correction"]}
    expected = {key: protocol["corrections_per_region"] for key in QUADRANTS}
    counts = Counter(row["quadrant"] for row in accepted.values())
    if counts != expected or len({row["initial_sha256"] for row in accepted.values()}) != len(accepted):
        raise ValueError("Quadrant allocation or uniqueness is incorrect.")
    per_episode = Counter((int(row["seed"]), int(row["episode"])) for row in telemetry)
    for key, row in accepted.items():
        x, y = float(row["initial_x"]), float(row["initial_y"])
        take, duration = int(row["takeover_step"]), int(row["expert_steps"])
        signs = tuple(np.sign([x, y]))
        if (signs != QUADRANTS[row["quadrant"]] or not 0.03 < max(abs(x), abs(y)) <= 0.070001
            or row["hold_step"] or len(row["trigger_state_sha256"]) != 64
            or not row["trigger_reason"] or not 0 < take < take + duration <= protocol["max_rollout_steps"]
            or per_episode[key] != duration or row["expert_final_phase"] != "hold"):
            raise ValueError(f"Invalid correction provenance for {key}")
    manifest = json.loads((root / "panda_lift_augmented" / "correction_manifest.json").read_text())
    if {(int(row["seed"]), int(row["episode"])) for row in manifest} != set(accepted):
        raise ValueError("Merged training episodes differ from the accepted corrections.")
    acquisition = list(rows_by_scene.values())
    attempted = [row for row in acquisition if row["takeover_step"] and not row["hold_step"]]
    steps = [int(row["takeover_step"]) for row in accepted.values()]
    phases = {}
    for expert_phase, human_phase in (("align", "approach"), ("descend", "descend"), ("grip", "grip")):
        selection = [row for row in telemetry if row["phase"] == expert_phase]
        phases[expert_phase] = {}
        for metric in ("translation_action_norm", "eef_speed_mm_s"):
            values = [float(row[metric]) for row in selection]
            phases[expert_phase][metric] = {"human": human[human_phase][metric],
                                           "expert": {"n": len(values), **speed_stats(values)}}
    summary = {
        "development_rollouts": len(acquisition),
        "development_hold_failures": sum(not row["hold_step"] for row in acquisition),
        "triggered_rollouts_that_recovered_without_expert": sum(
            bool(row["hold_step"] and row["takeover_step"]) for row in acquisition),
        "attempted_expert_recoveries": len(attempted),
        "accepted_episodes": len(accepted),
        "accepted_frames": sum(int(row["expert_steps"]) for row in accepted.values()),
        "accepted_by_quadrant": dict(counts),
        "accepted_by_trigger": dict(Counter(row["trigger_reason"] for row in accepted.values())),
        "takeover_steps": {"min": min(steps), "max": max(steps), **speed_stats(steps)},
        "phase_statistics": phases,
    }
    with (root / "collection_summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    summarize(parser.parse_args().result_directory)
