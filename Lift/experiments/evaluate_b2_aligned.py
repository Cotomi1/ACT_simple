"""Select aligned B2 on development scenes and test against the same recommended baseline as A2."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from align_act_study import AUGMENTATION, CONTROLLER, RECOMMENDED_HASH, SHARED_CONFIG, sha256
from evaluate_asymmetric_b2 import DISTRIBUTIONS, evaluate_cases, select, verify_fresh_test
from run_dynamic_view_study import evaluate_requests, write_json
from summarize_correction import summarize


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(root, training, result):
    selected = load(root / "selected_checkpoint.json")
    lines = ["# B2 非对称残差 SAC 对齐最终基线", "",
             "冻结队友推荐 ACT，沿用每 10 步重观测与 20 步重叠融合。残差 Actor 每步读取新视觉特征。"
             "离线回放、Critic 预热和在线训练均从此基础动作控制器生成。", "",
             f"在线步数 {training['online_steps']:,}，Critic 单独预热 {training['warmup']['updates']:,} 次。"
             f"选中 {selected['selected_step']:,} 步，普通摆位优先门槛为 {selected['normal_hold_floor']}/60，"
             f"选中检查点{'达到' if selected['passed_normal_floor'] else '低于'}该门槛。", "",
             "| 开发集策略 | 普通持续抬起 / 60 | 扩大持续抬起 / 60 |", "|---|---:|---:|"]
    for name, score in selected["development"].items():
        label = "推荐权重 + 融合" if name == "shared" else f"B2 {name} 步"
        lines.append(f"| {label} | {score['normal']['hold_step']['successes']} | {score['wide']['hold_step']['successes']} |")
    lines += ["", "| 摆位 | 首次抬起 | 持续抬起 | 用时中位步数 | 首抬救回 / 丢失 | 保持救回 / 丢失 | 共同成功步差 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for dist, label in (("normal", "普通"), ("wide", "扩大")):
        block = result[dist]
        a, b = (block["arms"][key] for key in ("shared", "residual"))
        first, hold = (block["b2_vs_recommended"][metric] for metric in ("first_lift_step", "hold_step"))
        lines.append(f"| {label} | {a['first_lift_step']['successes']} → {b['first_lift_step']['successes']} | "
                     f"{a['hold_step']['successes']} → {b['hold_step']['successes']} | "
                     f"{a['hold_step']['median_steps']} → {b['hold_step']['median_steps']} | "
                     f"{first['rescued']} / {first['lost']} | {hold['rescued']} / {hold['lost']} | {hold['median_step_delta']} |")
    lines += ["", "两种摆位各 100 个锁定初态，基线与第 1 项盲测为同一批逐局记录。每步 0.05 秒。",
              "步差按同初态的 B2 减未加残差的推荐方案计算。"]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(4, 5, 6), default=5)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    baseline = args.baseline_results.resolve(strict=True)
    training = load(root / "train" / "training_summary.json")
    reference = load(baseline / "protocol.json")
    if training["base_checkpoint_sha256"] != RECOMMENDED_HASH or training["base_replan_stride"] != 10 or (
        sha256(weights) != RECOMMENDED_HASH or reference["starting_checkpoint_sha256"] != RECOMMENDED_HASH
        or any(reference[k] != value for k, value in CONTROLLER.items())
    ):
        raise ValueError("B2 and the paired reference must use the locked recommended ACT with 20/10 fusion.")
    protocol = load(Path(__file__).with_name("asymmetric_residual_b2_protocol.json"))
    protocol.update(CONTROLLER, starting_checkpoint_sha256=RECOMMENDED_HASH,
                    development_reference_labels=[], historical_paired_reference=str(baseline),
                    test_normal=AUGMENTATION["test_normal"], test_wide=AUGMENTATION["test_wide"],
                    comparisons={"b2_vs_recommended": ["shared", "residual"]})
    manifest = root / "protocol.json"
    write_json(manifest, protocol)
    with TemporaryDirectory(prefix="b2_dev_") as folder:
        template = Path(folder)
        copyfile(weights, template / "model.safetensors")
        copyfile(SHARED_CONFIG, template / "config.json")
        write_json(template / "experiment.json", {"variant": "original"})
        jobs = [(f"dev_shared_{dist}", protocol[f"development_{dist}"], dist == "wide",
                 template, "clear", False) for dist in DISTRIBUTIONS]
        evaluate_requests(root, jobs, args.workers, overlap=True)
    jobs = [(f"dev_{step}_{dist}", protocol[f"development_{dist}"], dist == "wide",
             "asymmetric_residual_b2.py", root / "train" / f"actor_{step}.pt")
            for dist in DISTRIBUTIONS for step in protocol["checkpoints"]]
    options = ("--base-weights", str(weights))
    evaluate_cases(root, jobs, args.workers, extra_args=options)
    model = select(root, protocol)
    for dist in DISTRIBUTIONS:
        reference_dir = root / f"eval_shared_{dist}"
        reference_dir.mkdir(exist_ok=True)
        copyfile(baseline / f"eval_recommended_{dist}" / "episodes.csv", reference_dir / "episodes.csv")
    jobs = [(f"eval_residual_{dist}", protocol[f"test_{dist}"], dist == "wide",
             "asymmetric_residual_b2.py", model) for dist in DISTRIBUTIONS]
    evaluate_cases(root, jobs, args.workers, extra_args=options)
    verify_fresh_test(root)
    if not (root / "comparison.json").exists():
        summarize(root, manifest)
    report(root, training, load(root / "comparison.json"))


if __name__ == "__main__":
    main()
