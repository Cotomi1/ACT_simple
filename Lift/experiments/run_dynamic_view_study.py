"""Screen, select, and score the two ACT variants on locked Lift scenes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory

from statistics import median

from summarize_correction import compare, load_rows


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "dynamic_view_protocol.json"
DISTRIBUTIONS = ("normal", "wide")
METRICS = ("first_lift_step", "hold_step")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, values):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cases(split):
    return {(seed, episode) for seed in split["seeds"] for episode in range(1, split["episodes_per_seed"] + 1)}


def checkpoint(root, variant, step):
    return root / variant / "checkpoints" / str(step)


def verify_training(root, protocol):
    match = ("seed", "shared_initial_sha256", "sample_order_sha256", "batch_size", "precision", "frames",
             "optimizer_lr", "weight_decay", "gradient_clip", "fused_adamw", "pretrained_backbone")
    evidence = {}
    for step in protocol["checkpoints"]:
        metadata = [json.loads((checkpoint(root, variant, step) / "experiment.json").read_text())
                    for variant in protocol["architectures"]]
        arms = {entry["variant"]: entry for entry in metadata}
        if set(arms) != set(protocol["architectures"]) or any(
            a["step"] != step or a["seed"] != protocol["seed"] or a["pretrained_backbone"]
            or a["batch_size"] != protocol["batch_size"] or a["frames"] != protocol["dataset"]["frames"]
            for a in metadata
        ):
            raise ValueError(f"Invalid training artifacts at step {step}.")
        if any(metadata[0][key] != metadata[1][key] for key in match):
            raise ValueError(f"Fair training comparison failed at step {step}.")
        evidence[str(step)] = {key: metadata[0][key] for key in match}
    write_json(root / "training_parity.json", evidence)


def run_shard(root, label, seed, episode_count, wide, model, condition, trace, overlap=False):
    stem = root / "evaluation_shards" / f"{label}_{seed}"
    expected = {(seed, episode) for episode in range(1, episode_count + 1)}
    target = stem
    retry = 0
    while target.exists():
        try:
            load_rows(target / "episodes.csv", expected, wide)
            if not trace or (target / "gate_trace.csv").is_file():
                return target
        except (ValueError, FileNotFoundError):
            pass
        retry += 1
        target = stem.with_name(f"{stem.name}_r{retry}")
    command = [sys.executable, "-u", str(HERE / "evaluate_dynamic_view_act.py"), "--checkpoint", str(model),
               "--output", str(target), "--seed", str(seed), "--episodes", str(episode_count),
               "--condition", condition]
    if wide:
        command.append("--wide")
    if trace:
        command.append("--trace")
    if overlap:
        command.append("--overlap-ensemble")
    log = target.with_suffix(".log")
    with log.open("w", encoding="utf-8") as file:
        proc = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{label}/{seed} failed. See {log}")
    load_rows(target / "episodes.csv", expected, wide)
    print(f"Completed {label}, seed {seed}: {episode_count} episodes.", flush=True)
    return target


def evaluate_requests(root, jobs, workers, *, overlap=False):
    (root / "evaluation_shards").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for label, split, wide, model, condition, trace in jobs:
            target = root / label
            if (target / "episodes.csv").exists() and (not trace or (target / "gate_trace.csv").exists()):
                load_rows(target / "episodes.csv", cases(split), wide)
                continue
            tasks = [pool.submit(run_shard, root, label, seed, split["episodes_per_seed"], wide,
                                 model, condition, trace, overlap) for seed in split["seeds"]]
            pending.append((target, tasks, trace))
        for target, tasks, trace in pending:
            paths = [task.result() for task in tasks]
            target.mkdir(exist_ok=True)
            if trace:
                write_csv(target / "gate_trace.csv", [row for path in paths for row in read_csv(path / "gate_trace.csv")])
            write_csv(target / "episodes.csv", [row for path in paths for row in read_csv(path / "episodes.csv")])


def validate_matches(groups):
    reference = groups[0]
    if any(data.keys() != reference.keys() or any(data[key]["initial_sha256"] != row["initial_sha256"]
                                                 for key, row in reference.items()) for data in groups[1:]):
        raise ValueError("Initial-state hash mismatch across policies, checkpoints or camera conditions.")
    return {row["initial_sha256"] for row in reference.values()}


def totals(rows):
    result = {"episodes": len(rows)}
    for metric in METRICS:
        steps = [int(row[metric]) for row in rows.values() if row[metric]]
        result[metric] = {"successes": len(steps), "median_steps": median(steps) if steps else None}
    return result


def stage_requests(protocol, stage, steps, models):
    return [(f"{stage}_{variant}_{step}_{dist}", protocol[f"{stage}_{dist}"], dist == "wide",
             models[variant, step], "clear", False)
            for dist in DISTRIBUTIONS for step in steps for variant in protocol["architectures"]]


def stage_rows(root, protocol, stage, steps):
    content = {}
    hashes = set()
    for dist in DISTRIBUTIONS:
        split = protocol[f"{stage}_{dist}"]
        groups = {(variant, step): load_rows(root / f"{stage}_{variant}_{step}_{dist}" / "episodes.csv",
                                             cases(split), dist == "wide")
                  for variant in protocol["architectures"] for step in steps}
        scenario_hashes = validate_matches(list(groups.values()))
        if hashes & scenario_hashes:
            raise ValueError(f"Ordinary and wide layouts overlap in {stage}.")
        hashes.update(scenario_hashes)
        content[dist] = groups
    return content, hashes


def split_stats(data, variants, steps):
    return {variant: {str(step): {dist: totals(data[dist][variant, step]) for dist in DISTRIBUTIONS}
                      for step in steps} for variant in variants}


def choose_checkpoints(development, variants, steps):
    selection = {}
    for variant in variants:
        common = {
            dist: [case for case in development[dist][variant, steps[0]]
                   if all(development[dist][variant, step][case]["hold_step"] for step in steps)]
            for dist in DISTRIBUTIONS
        }
        scores = {}
        for step in steps:
            count = sum(bool(row["hold_step"]) for dist in DISTRIBUTIONS
                        for row in development[dist][variant, step].values())
            times = [int(development[dist][variant, step][case]["hold_step"]) for dist in DISTRIBUTIONS
                     for case in common[dist]]
            scores[step] = {"sustained_successes": count, "common_success_median_steps": median(times) if times else None}
        def rank(step):
            held = scores[step]["common_success_median_steps"]
            return (-scores[step]["sustained_successes"], held if held is not None else float("inf"), step)
        selection[variant] = {"step": min(steps, key=rank), "common_successes": sum(map(len, common.values())),
                              "development_scores": scores}
    return selection


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def classify_blind(root, protocol, used_hashes):
    comparison = {}
    for dist in DISTRIBUTIONS:
        split = protocol[f"test_{dist}"]
        groups = {(variant, condition): load_rows(root / f"test_{variant}_{condition}_{dist}" / "episodes.csv",
                                                  cases(split), dist == "wide")
                  for variant in protocol["architectures"] for condition in protocol["test_conditions"]}
        scenario_hashes = validate_matches(list(groups.values()))
        if scenario_hashes & used_hashes:
            raise ValueError(f"Repeated {dist} initial states in blind evaluation.")
        used_hashes.update(scenario_hashes)
        comparison[dist] = {}
        for condition in protocol["test_conditions"]:
            original, gated = groups["original", condition], groups["gated", condition]
            comparison[dist][condition] = {
                "original": totals(original), "gated": totals(gated),
                "gated_vs_original": {metric: compare(original, gated, metric) for metric in METRICS},
                "occlusion_vs_clear": {variant: {metric: compare(groups[variant, "clear"], groups[variant, condition], metric)
                                                  for metric in METRICS} for variant in protocol["architectures"]},
            }
    return comparison


def run_study(root, protocol, workers, models):
    steps, variants = protocol["checkpoints"], protocol["architectures"]
    evaluate_requests(root, stage_requests(protocol, "screen", steps, models), workers)
    screened, screen_hashes = stage_rows(root, protocol, "screen", steps)
    candidates = {steps[-1]}
    for variant in variants:
        counts = {step: sum(bool(row["hold_step"]) for dist in DISTRIBUTIONS
                            for row in screened[dist][variant, step].values()) for step in steps}
        candidates.update(step for step in steps if counts[step] >= max(counts.values()) - protocol["screen_max_success_gap"])
    candidates = sorted(candidates)
    write_json(root / "screening.json", {"retained_steps": candidates, "scores": split_stats(screened, variants, steps)})
    print(f"Retained full development checkpoints: {candidates}.", flush=True)
    evaluate_requests(root, stage_requests(protocol, "development", candidates, models), workers)
    development, development_hashes = stage_rows(root, protocol, "development", candidates)
    if screen_hashes & development_hashes:
        raise ValueError("The screening set and full development set overlap.")
    selected = choose_checkpoints(development, variants, candidates)
    for variant in variants:
        model = checkpoint(root, variant, selected[variant]["step"])
        selected[variant]["checkpoint"] = str(model.relative_to(root))
        selected[variant]["sha256"] = sha256(model / "model.safetensors")
    locked = root / "selected_checkpoints.json"
    payload = {"selected": selected, "development": split_stats(development, variants, candidates)}
    if locked.exists():
        if json.loads(locked.read_text()) != json.loads(json.dumps(payload)):
            raise ValueError("Existing checkpoint selection differs from the locked development outputs.")
    else:
        write_json(locked, payload)
    print(f"Locked checkpoint steps: { {model: entry['step'] for model, entry in selected.items()} }", flush=True)

    jobs = [(f"test_{variant}_{condition}_{dist}", protocol[f"test_{dist}"], dist == "wide",
             models[variant, selected[variant]["step"]], condition, variant == "gated")
            for condition in protocol["test_conditions"] for dist in DISTRIBUTIONS for variant in variants]
    evaluate_requests(root, jobs, workers)
    known = screen_hashes | development_hashes
    for sibling in ("augmentation_results", "augmentation_v2", "residual_rl_results", "residual_asymmetric_results",
                    "residual_asymmetric_v2_results"):
        for file in (root.parent / sibling).glob("*/episodes.csv"):
            known.update(row["initial_sha256"] for row in read_csv(file) if row.get("initial_sha256"))
    comparison = classify_blind(root, protocol, known)
    write_json(root / "comparison.json", comparison)
    print("Verified initial-state hashes and paired scores for both layouts and all camera conditions.", flush=True)
    from report_dynamic_view_study import report

    report(root, protocol, comparison, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(4, 5, 6), default=5)
    args = parser.parse_args()
    root = args.output.resolve(strict=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    verify_training(root, protocol)
    native = Path.home() / "lift_cache"
    native.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="view_act_eval_", dir=native) as staging:
        models = {}
        for variant in protocol["architectures"]:
            for step in protocol["checkpoints"]:
                original = checkpoint(root, variant, step)
                local = Path(staging) / f"{variant}_{step}"
                local.mkdir()
                for name in ("config.json", "experiment.json", "model.safetensors"):
                    copy2(original / name, local / name)
                if sha256(original / "model.safetensors") != sha256(local / "model.safetensors"):
                    raise ValueError(f"Evaluation checkpoint copy mismatch: {variant}/{step}.")
                models[variant, step] = local
        run_study(root, protocol, args.workers, models)


if __name__ == "__main__":
    main()
