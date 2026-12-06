"""Measure human-demo action and end-effector speeds by grasp phase."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from correction import make_lift
from data import RAW_PATH


def speed_stats(values):
    return dict(zip(("p25", "p50", "p75", "p90"), np.quantile(values, (0.25, 0.50, 0.75, 0.90)).tolist()))


def calibrate(source):
    by_phase = defaultdict(lambda: defaultdict(list))
    env = make_lift(images=False)
    demos_used = 0
    try:
        with h5py.File(source, "r") as file:
            for demo in file["data"].values():
                action = np.asarray(demo["actions"])
                closed = action[:, -1] > 0
                events = np.flatnonzero(closed[:-2] & closed[1:-1] & closed[2:])
                if not len(events) or events[0] < 6:
                    continue
                demos_used += 1
                first = int(events[0])
                env.reset_from_xml_string(demo.attrs["model_file"])
                site = env.robots[0].eef_site_id["right"]
                positions = []
                for state in demo["states"]:
                    env.sim.set_state_from_flattened(state)
                    env.sim.forward()
                    positions.append(env.sim.data.site_xpos[site].copy())
                speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 20 * 1000
                action_delta = np.linalg.norm(np.diff(action[:, :3], axis=0, prepend=action[:1, :3]), axis=1)
                for phase, start, stop in (
                    ("approach", 0, first - 5),
                    ("descend", first - 5, first),
                    ("grip", first, min(first + 5, len(speed))),
                ):
                    measures = by_phase[phase]
                    for key, values in (
                        ("translation_action_norm", np.linalg.norm(action[:, :3], axis=1)),
                        ("rotation_action_norm", np.linalg.norm(action[:, 3:6], axis=1)),
                        ("translation_action_slew", action_delta),
                        ("eef_speed_mm_s", speed),
                    ):
                        measures[key].extend(values[start:stop])
    finally:
        env.close()
    phases = {phase: {key: dict(n=len(values), **speed_stats(values)) for key, values in measures.items()}
              for phase, measures in by_phase.items()}
    if demos_used == 0 or set(phases) != {"approach", "descend", "grip"}:
        raise ValueError("Could not locate usable human grasp segments.")
    return {"demos_used": demos_used, "sample_hz": 20, "phase_statistics": phases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.source)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))
