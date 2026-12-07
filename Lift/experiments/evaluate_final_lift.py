"""Evaluate the recommended Lift ACT weights using the fixed 20/10 deployment controller."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from statistics import median

from correction import EPISODE_LIMIT, HOLD_STEPS, make_scene, reset_scene, run_policy, state_hash
from infer import DEFAULT_CHECKPOINT, load_policy
from run_dynamic_view_study import write_csv, write_json
from summarize_correction import compare, load_rows
from temporal_ensemble import ENSEMBLE_COEFF, FINAL_HORIZON, TemporalEnsemble


TEST_SEEDS = {"normal": (9001, 9002, 9003, 9004), "wide": (9101, 9102, 9103, 9104)}
EPISODES_PER_SEED = 25
ARMS = {"shared_ensemble": (False, True), "recommended_queue": (True, False),
        "recommended_ensemble": (True, True)}
METRICS = ("first_lift_step", "hold_step")


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def make_policy(weights, config, device, ensemble):
    policy = load_policy(weights, device, config_path=config)
    if policy.config.chunk_size != 100 or policy.config.temporal_ensemble_coeff is not None:
        raise ValueError("Expected 100 network outputs and stock ACT action decoding.")
    policy.config.n_action_steps = FINAL_HORIZON
    return TemporalEnsemble(policy) if ensemble else policy


def evaluate(args):
    policy = make_policy(args.weights, args.config, args.device, args.ensemble)
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_scene(args.seed)
    rows = []
    try:
        if env.control_freq != 20 or env.reward_shaping:
            raise RuntimeError("Expected 20 Hz control and standard sparse Lift success.")
        for episode in range(1, args.episodes + 1):
            obs = reset_scene(env, args.seed, episode, args.wide)
            init = state_hash(env)
            x, y = obs["cube_pos"][:2].copy()
            result, actions, _ = run_policy(env, policy, obs)
            steps = len(actions)
            if args.ensemble:
                replans, blended = policy.replans, policy.blends
                if replans != (steps + 9) // 10 or blended != max(steps - 10, 0):
                    raise RuntimeError("Unexpected observation cadence or blend coverage.")
            else:
                replans, blended = (steps + 19) // 20, 0
            rows.append(dict(seed=args.seed, episode=episode, wide=int(args.wide), initial_sha256=init,
                             initial_x=x, initial_y=y, **result, executed_steps=steps,
                             observation_queries=replans, blended_steps=blended))
            print(f"{args.seed}/{episode} first={result['first_lift_step']} hold={result['hold_step']} "
                  f"queries={replans} blended={blended}", flush=True)
    finally:
        env.close()
    write_csv(args.output / "episodes.csv", rows)


def smoke():
    from types import SimpleNamespace
    import torch

    class FixedChunks:
        config = SimpleNamespace(chunk_size=100)

        def reset(self):
            self.count = 0

        def predict_action_chunk(self, batch):
            self.count += 1
            return torch.arange(100, dtype=torch.float64)[None, :, None] + 100 * (self.count - 1)

    controller = TemporalEnsemble(FixedChunks())
    for step in range(35):
        assert controller.needs_observation == (step % 10 == 0)
        plan, offset = divmod(step, 10)
        new = 100 * plan + offset
        expected = new if plan == 0 else new - 90 * (1 - controller.new_weight)
        torch.testing.assert_close(controller.select_action({}).squeeze(), torch.tensor(expected, dtype=torch.float64))
        assert all(chunk.shape[1] == 20 for _, chunk in controller.chunks)
    assert controller.blends == 25 and controller.replans == 4
    controller.reset()
    assert controller.needs_observation and controller.select_action({}).item() == 0
    print("PASS: 100 outputs / 20 kept / 10 stride; absolute-step alignment, overlap weights, expiry and reset.")


def run_shard(root, name, weights, config, ensemble, dist, seed, device):
    stem = target = root / "shards" / f"{name}_{dist}_{seed}"
    expected = {(seed, episode) for episode in range(1, EPISODES_PER_SEED + 1)}
    wide = dist == "wide"
    retry = 0
    while target.exists():
        try:
            return load_rows(target / "episodes.csv", expected, wide)
        except (ValueError, FileNotFoundError):
            retry += 1
            target = stem.with_name(f"{stem.name}_retry{retry}")
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "evaluate", "--weights", str(weights),
               "--config", str(config), "--output", str(target), "--device", device,
               "--seed", str(seed), "--episodes", str(EPISODES_PER_SEED)]
    if wide:
        command.append("--wide")
    if ensemble:
        command.append("--ensemble")
    log = target.with_suffix(".log")
    with log.open("w", encoding="utf-8") as file:
        proc = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{name}/{dist}/{seed} failed. See {log}")
    rows = load_rows(target / "episodes.csv", expected, wide)
    print(f"Completed {name}/{dist}/{seed}, n={len(rows)}.", flush=True)
    return rows


def stats(rows):
    results = {"episodes": len(rows)}
    for metric in METRICS:
        steps = [int(row[metric]) for row in rows.values() if row[metric]]
        results[metric] = {"successes": len(steps), "median_steps": median(steps) if steps else None}
    return results


def write_report(output, results):
    labels = {"shared_queue": "共享 10k · 20 步直执行", "shared_ensemble": "共享 10k · 20/10 融合",
              "recommended_queue": "队友权重 · 20 步直执行", "recommended_ensemble": "队友权重 · 20/10 融合",
              "b2": "共享 10k + B2 残差"}
    lines = ["# Lift 最终推荐权重闭环测试", "",
             "按原 Lift 时序集成实验采用指数系数 0.01，旧块和新块的权重分别为 0.502500 和 0.497500。"
             "控制频率 20 Hz，ACT 每次生成 100 步动作，保留前 20 步，每执行 10 步采集新观测。"
             "第 11 步开始，对同一执行时刻的两份预测做加权平均，再转换到 Panda 控制坐标系。", "",
             "队友提供单独的 safetensors 文件。评估使用已严格加载通过的共享 10k ACT 配置模板，归一化统计由权重文件加载。"
             "推荐权重及配置模板的哈希见 `protocol.json`。", "",
             "普通、扩大摆位各 100 局，逐局复用 B2 的锁定初态。共享 10k 直执行与 B2 的数据来自历史评估，"
             "其余三组在本轮重跑。评测上限 200 个控制步，首次抬起为越过原 Lift 高度阈值，持续抬起要求连续 10 步。", "",
             "| 摆位 | 模型与执行方式 | 首次抬起 / 100 | 持续抬起 / 100 | 持续抬起中位步数 |",
             "|---|---|---:|---:|---:|"]
    for dist, name in (("normal", "普通"), ("wide", "扩大")):
        for arm, metrics in results[dist]["arms"].items():
            lines.append(f"| {name} | {labels[arm]} | {metrics['first_lift_step']['successes']} | "
                         f"{metrics['hold_step']['successes']} | {metrics['hold_step']['median_steps']} |")
    lines.extend(["", "## 最终推荐方案与各对照的持续抬起配对结果", "",
                  "| 摆位 | 对照 | 救回 / 丢失 | 共同成功局中位步差 |", "|---|---|---:|---:|"])
    for dist, name in (("normal", "普通"), ("wide", "扩大")):
        for arm in ("shared_queue", "shared_ensemble", "recommended_queue", "b2"):
            row = results[dist]["paired"][f"recommended_ensemble_vs_{arm}"]["hold_step"]
            lines.append(f"| {name} | {labels[arm]} | {row['rescued']} / {row['lost']} | {row['median_step_delta']} |")
    lines.extend(["", "步差为推荐方案减对照，每步 0.05 秒。首次抬起的配对结果和精确 McNemar 检验见 `comparison.json`。", "",
                  "## 复现", "", "在 WSL 的 ACT_simple 仓库根目录运行。", "", "```bash",
                  "source ~/.venvs/final-pj-lift-augmentation/bin/activate",
                  "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1",
                  "python Lift/infer.py ../model.safetensors --device cuda --overlap-ensemble",
                  'python Lift/experiments/evaluate_final_lift.py study --weights ../model.safetensors \\',
                  "    --reference ../residual_asymmetric_v2_results --output ../final_recommended_repeat",
                  "```", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def study(args):
    from tempfile import TemporaryDirectory

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "shards").mkdir(exist_ok=True)
    shared = DEFAULT_CHECKPOINT / "model.safetensors"
    config = DEFAULT_CHECKPOINT / "config.json"
    config_copy = args.output / "config.json"
    fingerprints = {"recommended": checksum(args.weights), "shared": checksum(shared), "act_config": checksum(config)}
    reference = json.loads((args.reference / "protocol.json").read_text(encoding="utf-8"))
    if reference["starting_checkpoint_sha256"] != fingerprints["shared"]:
        raise ValueError("The historical B2 control used a different shared checkpoint.")
    protocol = {
        "sha256": fingerprints, "recommended_weights": str(args.weights.resolve()),
        "control_hz": 20, "network_chunk": 100, "kept_steps": FINAL_HORIZON, "overlap_stride": 10,
        "ensemble_coeff": ENSEMBLE_COEFF, "oldest_weight_first": True,
        "episode_limit": EPISODE_LIMIT, "hold_steps": HOLD_STEPS, "episodes_per_seed": EPISODES_PER_SEED,
        "seed_splits": TEST_SEEDS, "historical_results": str(args.reference.resolve()), "workers": args.workers,
    }
    manifest = args.output / "protocol.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(protocol)):
            raise ValueError("Use a separate output directory when changing the locked run configuration.")
    copyfile(config, config_copy)
    write_json(manifest, protocol)
    with TemporaryDirectory(prefix="final_lift_eval_") as cache, ThreadPoolExecutor(max_workers=args.workers) as pool:
        paths = {}
        for name, source in (("recommended", args.weights), ("shared", shared)):
            path = Path(cache) / f"{name}.safetensors"
            copyfile(source, path)
            if checksum(path) != fingerprints[name]:
                raise ValueError(f"Mismatched local cache for {name}.")
            paths[name] = path
        # Submit the requested deployment first, followed by the two paired controls.
        tasks = {(name, dist): [pool.submit(run_shard, args.output, name,
                                            paths["recommended" if recommended else "shared"], config_copy,
                                            ensemble, dist, seed, args.device) for seed in seeds]
                 for name in ("recommended_ensemble", "shared_ensemble", "recommended_queue")
                 for dist, seeds in TEST_SEEDS.items() for recommended, ensemble in [ARMS[name]]}
        evaluated = {}
        for (name, dist), shards in tasks.items():
            rows = {case: row for shard in shards for case, row in shard.result().items()}
            out = args.output / f"eval_{name}_{dist}"
            out.mkdir(exist_ok=True)
            write_csv(out / "episodes.csv", list(rows.values()))
            evaluated[name, dist] = rows
    results = {}
    for dist, seeds in TEST_SEEDS.items():
        expected = {(seed, i) for seed in seeds for i in range(1, EPISODES_PER_SEED + 1)}
        baseline = load_rows(args.reference / f"eval_shared_{dist}" / "episodes.csv", expected, dist == "wide")
        b2 = load_rows(args.reference / f"eval_residual_{dist}" / "episodes.csv", expected, dist == "wide")
        rows = {"shared_queue": baseline, "shared_ensemble": evaluated["shared_ensemble", dist],
                "recommended_queue": evaluated["recommended_queue", dist],
                "recommended_ensemble": evaluated["recommended_ensemble", dist], "b2": b2}
        if any(set(arm) != expected or any(arm[case]["initial_sha256"] != baseline[case]["initial_sha256"]
                                           for case in expected) for arm in rows.values()):
            raise ValueError(f"Mismatched initial scenes in {dist}.")
        contrasts = {f"recommended_ensemble_vs_{arm}": (arm, "recommended_ensemble")
                     for arm in rows if arm != "recommended_ensemble"}
        contrasts.update(shared_ensemble_vs_shared_queue=("shared_queue", "shared_ensemble"),
                         recommended_queue_vs_shared_queue=("shared_queue", "recommended_queue"))
        results[dist] = {"arms": {arm: stats(episodes) for arm, episodes in rows.items()},
                         "paired": {name: {metric: compare(rows[left], rows[right], metric) for metric in METRICS}
                                    for name, (left, right) in contrasts.items()}}
    if checksum(args.weights) != fingerprints["recommended"]:
        raise ValueError("The recommended weight file changed during the test.")
    write_json(args.output / "comparison.json", results)
    write_report(args.output, results)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "evaluate", "study"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, choices=(4, 5, 6), default=5)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--ensemble", action="store_true")
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke()
    else:
        if args.weights is None or args.output is None:
            parser.error("evaluate and study require --weights and --output")
        if args.mode == "evaluate":
            if args.seed is None or args.episodes < 1:
                parser.error("evaluate requires --seed and positive --episodes")
            evaluate(args)
        else:
            if args.reference is None:
                parser.error("study requires --reference pointing to the B2 result directory")
            study(args)


if __name__ == "__main__":
    main()
