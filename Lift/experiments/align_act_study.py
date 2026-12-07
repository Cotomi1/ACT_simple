"""Run the augmentation or camera-gate study with the final 20/10 ACT controller."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from run_dynamic_view_study import (
    cases, classify_blind, evaluate_requests, read_csv, sha256, validate_matches, write_json,
)
from summarize_correction import compare, summarize, load_rows
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from temporal_ensemble import ENSEMBLE_COEFF


SHARED_CONFIG = HERE.parent / "outputs" / "checkpoints" / "010000" / "pretrained_model" / "config.json"
RECOMMENDED_HASH = "b59fbf3f170f036900e9df715467c82a061f5c602482cbd650ebba50152bab6a"
SPREADS = ("normal", "wide")
CONTROLLER = dict(control_hz=20, network_chunk_size=100, retained_steps=20, replan_stride=10,
                  exponential_coefficient=ENSEMBLE_COEFF)
AUGMENTATION = {
    **CONTROLLER,
    "starting_checkpoint_sha256": RECOMMENDED_HASH,
    "evaluation_arms": ["recommended", "original", "augmented"],
    "comparisons": {"original_vs_recommended": ["recommended", "original"],
                    "augmented_vs_recommended": ["recommended", "augmented"],
                    "augmented_vs_original": ["original", "augmented"]},
    "test_normal": {"seeds": [10001, 10002, 10003, 10004], "episodes_per_seed": 25},
    "test_wide": {"seeds": [10101, 10102, 10103, 10104], "episodes_per_seed": 25},
}


def stage_checkpoint(source, target):
    target.mkdir()
    for name in ("config.json", "experiment.json", "model.safetensors"):
        copyfile(source / name, target / name)
    if sha256(source / "model.safetensors") != sha256(target / "model.safetensors"):
        raise ValueError("Native evaluation checkpoint copy did not match its source.")
    return target


def verify_trace(root, distributions, conditions):
    for dist in distributions:
        for condition in conditions:
            panel = root / f"test_gated_{condition}_{dist}"
            rows = read_csv(panel / "episodes.csv")
            expected = {(row["seed"], row["episode"]): int(row["executed_steps"]) for row in rows}
            observed = dict.fromkeys(expected, 0)
            for trace in read_csv(panel / "gate_trace.csv"):
                case = trace["seed"], trace["episode"]
                step = int(trace["step"])
                observed[case] += 1
                start = (step - 1) // 10 * 10 + 1
                previous = int(trace["older_source_step"]) if trace["older_source_step"] else None
                if int(trace["source_step"]) != start or previous != (start - 10 if start > 1 else None):
                    raise ValueError("Gate traces do not match the two action prediction windows.")
            if observed != expected:
                raise ValueError("Gate trace length does not match the closed-loop episode.")


def gates(args, cache):
    from report_dynamic_view_study import plot_gates

    root = args.output
    prior = args.source
    protocol = json.loads((prior / "protocol.json").read_text(encoding="utf-8"))
    old = json.loads((prior / "selected_checkpoints.json").read_text(encoding="utf-8"))["selected"]
    models = {}
    for variant in ("original", "gated"):
        selected = old[variant]
        source = prior / selected["checkpoint"]
        if selected["step"] != 10_000 or sha256(source / "model.safetensors") != selected["sha256"]:
            raise ValueError("Prior gate study checkpoint does not match its locked 10k model.")
        models[variant] = stage_checkpoint(source, cache / variant)
    protocol.update(CONTROLLER, historical_locked_test=str(prior.resolve()), evaluation_workers=args.workers,
                    executed_steps_per_prediction=10,
                    gate_phase_definition="Previous phase rules; newest and older queries logged at 10-step spacing.",
                    checkpoint_sha256={name: record["sha256"] for name, record in old.items()})
    write_json(root / "protocol.json", protocol)
    jobs = [(f"test_{variant}_{condition}_{dist}", protocol[f"test_{dist}"], dist == "wide",
             models[variant], condition, variant == "gated") for condition in protocol["test_conditions"]
            for dist in SPREADS for variant in models]
    evaluate_requests(root, jobs, args.workers, overlap=True)
    result = classify_blind(root, protocol, set())
    timing = {}
    for dist in SPREADS:
        expected = cases(protocol[f"test_{dist}"])
        timing[dist] = {}
        for condition in protocol["test_conditions"]:
            timing[dist][condition] = {}
            for variant in models:
                filename = f"test_{variant}_{condition}_{dist}/episodes.csv"
                before, after = [load_rows(base / filename, expected, dist == "wide") for base in (prior, root)]
                validate_matches([before, after])
                timing[dist][condition][variant] = {metric: compare(before, after, metric)
                                                    for metric in ("first_lift_step", "hold_step")}
    verify_trace(root, SPREADS, protocol["test_conditions"])
    write_json(root / "comparison.json", result)
    write_json(root / "paired_vs_previous_execution.json", timing)
    plot_gates(root, protocol["test_conditions"])
    report(root, result, gate=True)


def augmentation(args, cache):
    root = args.output
    if sha256(args.weights) != RECOMMENDED_HASH:
        raise ValueError("The frozen recommended baseline weight has a different hash.")
    base = cache / "recommended"
    base.mkdir()
    copyfile(args.weights, base / "model.safetensors")
    copyfile(SHARED_CONFIG, base / "config.json")
    write_json(base / "experiment.json", {"variant": "original"})
    models = {"recommended": base}
    metadata = {}
    for arm in ("original", "augmented"):
        source = root / f"train_{arm}" / "checkpoint"
        metadata[arm] = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
        models[arm] = stage_checkpoint(source, cache / arm)
    keys = ("seed", "steps", "batch_size", "lr", "weight_decay", "grad_clip", "precision",
            "starting_checkpoint_sha256", "normalization_sha256")
    if any(metadata["original"][k] != metadata["augmented"][k] for k in keys):
        raise ValueError("Augmentation comparison training parameters disagree.")
    protocol = dict(AUGMENTATION, training={arm: row for arm, row in metadata.items()}, evaluation_workers=args.workers)
    write_json(root / "protocol.json", protocol)
    jobs = [(f"eval_{arm}_{dist}", protocol[f"test_{dist}"], dist == "wide", model, "clear", False)
            for dist in SPREADS for arm, model in models.items()]
    evaluate_requests(root, jobs, args.workers, overlap=True)
    for dist in SPREADS:
        expected = cases(protocol[f"test_{dist}"])
        new = load_rows(root / f"eval_recommended_{dist}" / "episodes.csv", expected, dist == "wide")
        hashes = {row["initial_sha256"] for row in new.values()}
        for historical in ("augmentation_results", "augmentation_v2", "residual_rl_results",
                           "residual_asymmetric_results", "residual_asymmetric_v2_results", "dynamic_view_gate_results",
                           "final_recommended_results"):
            for path in (root.parent / historical).glob("*/episodes.csv"):
                if any(row.get("initial_sha256") in hashes for row in read_csv(path)):
                    raise ValueError(f"Augmentation test scenes overlap {path}.")
    if not (root / "comparison.json").exists():
        summarize(root, root / "protocol.json")
    report(root, json.loads((root / "comparison.json").read_text(encoding="utf-8")), gate=False)


def report(root, results, *, gate):
    names = {"recommended": "未续训推荐权重", "original": "原版" if gate else "原始数据续训",
             "augmented": "纠错增强续训", "gated": "动态门控"}
    conditions = {"clear": "无遮挡", "mask_third": "遮挡第三人称", "mask_wrist": "遮挡腕部"}
    title = "动态门控 ACT 对齐复测" if gate else "纠错数据增强对齐复测"
    lines = [f"# {title}", "", "所有组按 20 Hz 执行，ACT 输出 100 步并保留前 20 步，每 10 步重新观测。"
             "重叠动作按绝对控制步对齐，指数融合系数为 0.01。持续抬起判据为连续 10 步。", ""]
    if gate:
        lines += ["使用原有的两份从零训练的 10k 权重和原门控试验的锁定初态，逐局配对。"
                  "阶段图绘制最近一次重规划实际上产生的视觉门控系数。重叠区的旧查询门控及新动作系数另外保存在逐步 CSV。", ""]
    else:
        lines += ["两组从同一推荐权重开始，归一化张量哈希固定，分别使用已校验的 200 与 248 条示范。"
                  "两组各续训 1,400 步，普通、扩大摆位各使用 100 个新锁定初态。", ""]
    lines += ["| 摆位 | 条件 | 模型 | 首次抬起 | 持续抬起 | 持续用时中位步数 |",
              "|---|---|---|---:|---:|---:|"]
    for dist, label in (("normal", "普通"), ("wide", "扩大")):
        panels = results[dist] if gate else {"clear": results[dist]["arms"]}
        for condition, panel in panels.items():
            for arm in (("original", "gated") if gate else ("recommended", "original", "augmented")):
                row = panel[arm]
                lines.append(f"| {label} | {conditions[condition]} | {names[arm]} | "
                             f"{row['first_lift_step']['successes']}/100 | {row['hold_step']['successes']}/100 | "
                             f"{row['hold_step']['median_steps']} |")
    lines += ["", "首次和持续抬起的救回、丢失、共同成功局用时差见 `comparison.json`。"]
    if gate:
        lines += ["", "旧执行方式与 20/10 融合的逐场景比较见 `paired_vs_previous_execution.json`。", "",
                  "![四阶段动态门控曲线](gate_phase_curves.png)"]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gate", "augmentation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--workers", type=int, choices=(4, 5, 6), default=4)
    args = parser.parse_args()
    if (args.mode == "gate" and args.source is None) or (args.mode == "augmentation" and args.weights is None):
        parser.error("Provide the prior gate result --source or recommended augmentation --weights.")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="lift_align_eval_") as cache:
        (gates if args.mode == "gate" else augmentation)(args, Path(cache))


if __name__ == "__main__":
    main()
