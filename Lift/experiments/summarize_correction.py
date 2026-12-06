"""Validate paired Lift test scenes and compare the three checkpoints."""

import argparse
import csv
import json
from math import comb
from pathlib import Path
from statistics import median


ARMS = ("shared", "original", "augmented")
METRICS = ("first_lift_step", "hold_step")


def load_rows(path, scenarios, wide):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    result = {(int(row["seed"]), int(row["episode"])): row for row in rows}
    if len(rows) != len(result) or set(result) != scenarios:
        raise ValueError(f"{path}: missing, unexpected, or duplicated test cases.")
    if any(bool(int(row["wide"])) != wide for row in rows):
        raise ValueError(f"{path}: wrong test distribution.")
    if len({row["initial_sha256"] for row in rows}) != len(scenarios):
        raise ValueError(f"{path}: initial states must be distinct within a split.")
    return result


def compare(baseline, augmented, metric):
    pairs = [(base[metric], augmented[key][metric]) for key, base in baseline.items()]
    rescued = sum(not a and bool(b) for a, b in pairs)
    lost = sum(bool(a) and not b for a, b in pairs)
    delta = [int(b) - int(a) for a, b in pairs if a and b]
    n_discordant = rescued + lost
    p_value = 1.0
    if n_discordant:
        p_value = min(1.0, 2 * sum(comb(n_discordant, i) for i in range(min(rescued, lost) + 1))
                      / 2**n_discordant)
    return dict(rescued=rescued, lost=lost, paired_successes=len(delta),
                median_step_delta=median(delta) if delta else None, exact_mcnemar_p=p_value)


def summarize(root, protocol_path, output_path=None):
    protocol = json.loads(protocol_path.read_text())
    arms = protocol.get("evaluation_arms", ARMS)
    comparisons = protocol.get("comparisons", {"augmented_vs_original": ["original", "augmented"]})
    development_states = set()
    development_dirs = [*root.glob("development_wide*"), *root.glob("dev_*")]
    for directory in sorted(development_dirs):
        if directory.is_dir():
            with (directory / "episodes.csv").open(newline="", encoding="utf-8") as file:
                development_states.update(row["initial_sha256"] for row in csv.DictReader(file))
    overall = {}
    used_test_states = set()
    for distribution in ("normal", "wide"):
        split = protocol[f"test_{distribution}"]
        expected = {(seed, episode) for seed in split["seeds"]
                    for episode in range(1, split["episodes_per_seed"] + 1)}
        rows = {arm: load_rows(root / f"eval_{arm}_{distribution}" / "episodes.csv", expected,
                               wide=distribution == "wide") for arm in arms}
        for key in expected:
            if len({rows[arm][key]["initial_sha256"] for arm in arms}) != 1:
                raise ValueError(f"Paired initial state mismatch at {distribution}/{key}")
        state_hashes = {row["initial_sha256"] for row in rows[arms[0]].values()}
        if state_hashes & (development_states | used_test_states):
            raise ValueError(f"{distribution}: test initial states overlap another split.")
        used_test_states.update(state_hashes)
        totals = {}
        for arm, data in rows.items():
            totals[arm] = {"episodes": len(data)}
            for metric in METRICS:
                observed = [int(row[metric]) for row in data.values() if row[metric]]
                totals[arm][metric] = dict(successes=len(observed),
                                           median_steps=median(observed) if observed else None)
        overall[distribution] = {
            "arms": totals,
            **{label: {metric: compare(rows[reference], rows[candidate], metric) for metric in METRICS}
               for label, (reference, candidate) in comparisons.items()},
        }

    output = output_path or root / "comparison.json"
    with output.open("x", encoding="utf-8") as file:
        json.dump(overall, file, indent=2)
        file.write("\n")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("correction_protocol.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summarize(args.result_directory, args.protocol, args.output)
