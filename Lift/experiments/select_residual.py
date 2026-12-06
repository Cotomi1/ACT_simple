"""Select a SAC checkpoint using fixed development scenarios."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from summarize_correction import load_rows


def select(root, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    candidates = {}
    for step in protocol["checkpoints"]:
        results = {}
        for spread in ("normal", "wide"):
            split = protocol[f"development_{spread}"]
            expected = {(seed, episode) for seed in split["seeds"]
                        for episode in range(1, split["episodes_per_seed"] + 1)}
            rows = load_rows(root / f"dev_{step}_{spread}" / "episodes.csv", expected, wide=spread == "wide")
            results.update({(spread, *case): row for case, row in rows.items()})
        candidates[step] = results
    reference = next(iter(candidates.values()))
    for case in reference:
        if len({rows[case]["initial_sha256"] for rows in candidates.values()}) != 1:
            raise ValueError(f"Development case is not matched across checkpoints: {case}")
    common = [case for case in reference if all(rows[case]["hold_step"] for rows in candidates.values())]
    scores = {}
    for step, rows in candidates.items():
        scores[step] = {
            spread: {"episodes": sum(case[0] == spread for case in rows),
                     "hold_successes": sum(case[0] == spread and bool(row["hold_step"]) for case, row in rows.items())}
            for spread in ("normal", "wide")
        }
        scores[step]["common_success_median_hold_step"] = median(
            int(rows[case]["hold_step"]) for case in common
        ) if common else None
    def rank(step):
        score = scores[step]
        common_time = score["common_success_median_hold_step"]
        return (-sum(score[spread]["hold_successes"] for spread in ("normal", "wide")),
                common_time if common_time is not None else float("inf"), step)

    chosen = min(candidates, key=rank)
    if "actor_checkpoint_template" in protocol:
        name = protocol["actor_checkpoint_template"].format(step=chosen)
    else:
        name = "sac_final.zip" if chosen == protocol["training_steps"] else f"sac_{chosen}_steps.zip"
    model = root / "train" / name
    with model.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    selection = {"selected_step": chosen, "checkpoint": str(model.relative_to(root)),
                 "sha256": sha256, "common_success_count": len(common), "development_scores": scores}
    with (root / "selected_checkpoint.json").open("x", encoding="utf-8") as file:
        json.dump(selection, file, indent=2)
        file.write("\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("residual_protocol.json"))
    args = parser.parse_args()
    select(args.result_directory, args.protocol)
