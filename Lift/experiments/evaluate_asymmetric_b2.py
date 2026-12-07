"""Select the B2 checkpoint on fixed development cases and run the held-out pair."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from summarize_correction import load_rows, compare, summarize


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "asymmetric_residual_b2_protocol.json"
DISTRIBUTIONS = ("normal", "wide")


def locked_cases(split):
    return {(seed, episode) for seed in split["seeds"] for episode in range(1, split["episodes_per_seed"] + 1)}


def evaluate_shard(root, name, seed, episodes, wide, script, model, extra_args=()):
    shard = root / "evaluation_shards" / f"{name}_{seed}"
    cases = {(seed, episode) for episode in range(1, episodes + 1)}
    base = shard
    attempt = 0
    while shard.exists():
        try:
            return load_rows(shard / "episodes.csv", cases, wide)
        except (ValueError, FileNotFoundError):
            attempt += 1
            shard = base.with_name(f"{base.name}_retry{attempt}")
    command = [sys.executable, "-u", str(HERE / script), "evaluate", "--seeds", str(seed),
               "--episodes", str(episodes), "--output", str(shard)]
    if model is not None:
        command += ["--model", str(model)]
    if wide:
        command.append("--wide")
    command.extend(extra_args)
    log = shard.with_suffix(".log")
    with log.open("w", encoding="utf-8") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name}/{seed} exited {result.returncode}. See {log}")
    print(f"Completed {name}, seed {seed}, {episodes} episodes.", flush=True)
    return load_rows(shard / "episodes.csv", cases, wide)


def evaluate_cases(root, requests, workers, *, extra_args=()):
    futures = {}
    (root / "evaluation_shards").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for name, split, wide, script, model in requests:
            output = root / name / "episodes.csv"
            if output.exists():
                load_rows(output, locked_cases(split), wide)
                continue
            futures[name] = [executor.submit(evaluate_shard, root, name, seed, split["episodes_per_seed"],
                                             wide, script, model, extra_args) for seed in split["seeds"]]
        for name, tasks in futures.items():
            rows = [row for task in tasks for row in task.result().values()]
            directory = root / name
            directory.mkdir(exist_ok=True)
            temp = directory / "episodes.partial"
            with temp.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(directory / "episodes.csv")


def counts(rows):
    result = {"episodes": len(rows)}
    for name in ("first_lift_step", "hold_step"):
        successful = [int(row[name]) for row in rows.values() if row[name]]
        result[name] = {"successes": len(successful), "median_steps": median(successful) if successful else None}
    return result


def select(root, protocol):
    candidates = [str(step) for step in protocol["checkpoints"]]
    models = ["shared", *protocol.get("development_reference_labels", ["prior24k"]), *candidates]
    stats = {model: {} for model in models}
    timings = {model: [] for model in models}
    for distribution in DISTRIBUTIONS:
        split = protocol[f"development_{distribution}"]
        data = {model: load_rows(root / f"dev_{model}_{distribution}" / "episodes.csv", locked_cases(split),
                                 distribution == "wide") for model in models}
        reference = data["shared"]
        for case, row in reference.items():
            if any(results[case]["initial_sha256"] != row["initial_sha256"] for results in data.values()):
                raise ValueError(f"Development initial state mismatch in {distribution}/{case}")
        common = [case for case in reference if all(data[model][case]["hold_step"] for model in models)]
        for model, rows in data.items():
            stats[model][distribution] = {**counts(rows), "hold_vs_shared": compare(reference, rows, "hold_step")}
            timings[model].extend(int(rows[case]["hold_step"]) for case in common)
    floor = stats["shared"]["normal"]["hold_step"]["successes"] - protocol["development_normal_max_net_losses"]
    for model in models:
        stats[model]["common_success_median_hold_step"] = median(timings[model]) if timings[model] else None
    eligible = [model for model in candidates if stats[model]["normal"]["hold_step"]["successes"] >= floor]

    def rank(model):
        score = stats[model]
        time = score["common_success_median_hold_step"]
        return (-score["wide"]["hold_step"]["successes"], -score["normal"]["hold_step"]["successes"],
                time if time is not None else float("inf"), int(model))

    selected = min(eligible or candidates, key=rank)
    weight = root / "train" / f"actor_{selected}.pt"
    with weight.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    selection = {"selected_step": int(selected), "checkpoint": str(weight.relative_to(root)),
                 "sha256": checksum, "normal_hold_floor": floor, "passed_normal_floor": selected in eligible,
                 "eligible_steps": [int(model) for model in eligible],
                 "common_success_count": len(timings["shared"]), "development": stats}
    output = root / "selected_checkpoint.json"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != selection:
            raise ValueError("An existing selection disagrees with the locked development results.")
    else:
        with output.open("x", encoding="utf-8") as file:
            json.dump(selection, file, indent=2)
            file.write("\n")
    print(f"Selected {selected} steps. Ordinary placement floor {floor}/60, passed={selected in eligible}.", flush=True)
    return weight


def hashes(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {row["initial_sha256"] for row in csv.DictReader(file)}


def verify_fresh_test(root):
    known = hashes(root / "offline" / "episodes.csv") | hashes(root / "train" / "episodes.csv")
    for name in ("augmentation_v2", "residual_rl_results", "residual_asymmetric_results"):
        for path in (root.parent / name).glob("eval_shared_*/episodes.csv"):
            known.update(hashes(path))
    for distribution in DISTRIBUTIONS:
        test = hashes(root / f"eval_shared_{distribution}" / "episodes.csv")
        if test & known:
            raise ValueError(f"Held-out {distribution} scenes overlap a training or historical test split.")


def write_report(root):
    selected = json.loads((root / "selected_checkpoint.json").read_text(encoding="utf-8"))
    training = json.loads((root / "train" / "training_summary.json").read_text(encoding="utf-8"))
    comparison = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    offline = json.loads((root / "offline" / "summary.json").read_text(encoding="utf-8"))
    chosen = selected["selected_step"]
    floor = selected["normal_hold_floor"]
    passed = "达到" if selected["passed_normal_floor"] else "低于"
    warm = training["warmup"]
    lines = ["# Lift B2 非对称残差 SAC", "", "## 训练与验证", "",
             f"- 离线回放包含 {offline['zero_normal']} 局普通零残差、{offline['zero_wide']} 局扩大零残差，"
             f"另有 {offline['perturbed_wide']} 局平滑扰动，共 {offline['transitions']:,} 个转移。",
             f"- Critic 独立更新 {warm['updates']:,} 次。Actor 权重哈希保持一致。"
             f"Critic 对留出轨迹折扣回报的平均绝对误差为 "
             f"{warm['holdout_return_mae_before']:.3f} → {warm['holdout_return_mae_after']:.3f}。",
             f"- 在线训练 {training['online_steps']:,} 步，每批 25% 来自固定基线回放。"
             "冻结共享 ACT，视觉刷新 20 Hz，折扣因子 0.95。第 200 步失败作为有限回合终点。",
             "- 最终推理只加载 400 维视觉 Actor，输出六维有界位姿残差。夹爪动作沿用 ACT。",
             "", "## 独立开发集", "",
             "| 模型 | 普通持续抬起 / 60 | 扩大持续抬起 / 60 |", "|---|---:|---:|"]
    for model, score in selected["development"].items():
        label = {"shared": "共享 10k", "prior24k": "上一版 24k"}.get(model, f"B2 {model} 步")
        lines.append(f"| {label} | {score['normal']['hold_step']['successes']} | {score['wide']['hold_step']['successes']} |")
    lines.extend(["", f"选中 {chosen:,} 步 Actor，普通摆位{passed} {floor}/60 的优先门槛。"
                  "检查点在盲测启动前写入选模记录。", "", "## 全新配对盲测", "",
                  "| 摆位 | 首次抬起，10k → B2 | 持续抬起，10k → B2 | 持续抬起中位步数，10k → B2 | "
                  "共同成功局中位步差 | 首次抬起救回 / 丢失 | 持续抬起救回 / 丢失 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for dist, label in (("normal", "普通"), ("wide", "扩大")):
        result = comparison[dist]
        shared, residual = (result["arms"][arm] for arm in ("shared", "residual"))
        first, hold = (result["b2_vs_shared"][metric] for metric in ("first_lift_step", "hold_step"))
        lines.append(f"| {label} | {shared['first_lift_step']['successes']} → {residual['first_lift_step']['successes']} | "
                     f"{shared['hold_step']['successes']} → {residual['hold_step']['successes']} | "
                     f"{shared['hold_step']['median_steps']} → {residual['hold_step']['median_steps']} | "
                     f"{hold['median_step_delta']} | {first['rescued']} / {first['lost']} | "
                     f"{hold['rescued']} / {hold['lost']} |")
    lines.extend(["", "每种摆位 100 局，共同成功局的步差按 B2 减共享 10k 计算，每步 0.05 秒。",
                  "逐局数据位于 `eval_shared_*` 和 `eval_residual_*`，完整配对统计见 `comparison.json`。",
                  "使用同一组预训练权重、一次在线训练和两个锁定摆位样本。B2 联合比较预热、锚定、奖励与动作约束。",
                  "", "## 复现", "", "在 WSL 的 ACT_simple 仓库根目录运行。复现使用新的输出目录。", "",
                  "```bash", "source ~/.venvs/final-pj-lift-augmentation/bin/activate",
                  "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1",
                  "out=../residual_asymmetric_v2_reproduction", 'mkdir -p "$out"',
                  "python Lift/experiments/asymmetric_residual_b2.py smoke",
                  'python Lift/experiments/asymmetric_residual_b2.py collect --output "$out/offline"',
                  'python Lift/experiments/asymmetric_residual_b2.py train --offline "$out/offline" --output "$out/train"',
                  'python Lift/experiments/evaluate_asymmetric_b2.py "$out" \\',
                  '    --prior ../residual_asymmetric_results/train/actor_24000.pt --workers 6', "```", ""])
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.output.resolve(strict=True)
    prior = args.prior.resolve(strict=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    with prior.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != protocol["previous_actor_sha256"]:
            raise ValueError("The prior comparison Actor does not match its locked 24k artifact.")
    development = []
    for distribution in DISTRIBUTIONS:
        split = protocol[f"development_{distribution}"]
        for label, script, model in [("shared", "correction.py", None),
                                     ("prior24k", "asymmetric_residual_lift.py", prior),
                                     *((step, "asymmetric_residual_b2.py", root / "train" / f"actor_{step}.pt")
                                       for step in protocol["checkpoints"])]:
            development.append((f"dev_{label}_{distribution}", split, distribution == "wide", script, model))
    evaluate_cases(root, development, args.workers)
    selected = select(root, protocol)
    blind = []
    for distribution in DISTRIBUTIONS:
        split = protocol[f"test_{distribution}"]
        blind.extend([(f"eval_shared_{distribution}", split, distribution == "wide", "correction.py", None),
                      (f"eval_residual_{distribution}", split, distribution == "wide", "asymmetric_residual_b2.py", selected)])
    evaluate_cases(root, blind, args.workers)
    verify_fresh_test(root)
    if not (root / "comparison.json").exists():
        summarize(root, PROTOCOL)
    write_report(root)


if __name__ == "__main__":
    main()
