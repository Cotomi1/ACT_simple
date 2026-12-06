"""Render scientific plots and a compact audit of the locked ACT results."""

from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_dynamic_view_study import read_csv, write_csv


PHASES = ("approach", "align", "grasp", "hold")
PHASE_LABELS = ("Approach", "Align", "Grasp", "Lift / hold")
DISTRIBUTIONS = {"normal": "普通", "wide": "扩大"}
CONDITION_LABELS = {"clear": "无遮挡", "mask_third": "遮挡第三人称", "mask_wrist": "遮挡腕部"}
ENGLISH_CONDITIONS = {"clear": "Both cameras", "mask_third": "Third-person masked", "mask_wrist": "Wrist masked"}
PALETTE = ("#156a8a", "#c16e27")


def phase_data(root, conditions):
    panels = {}
    export = []
    for condition in conditions:
        for distribution in DISTRIBUTIONS:
            path = root / f"test_gated_{condition}_{distribution}" / "gate_trace.csv"
            by_episode_phase = defaultdict(list)
            for row in read_csv(path):
                if row["success"] == "1":
                    key = (row["phase"], row["seed"], row["episode"])
                    by_episode_phase[key].append((float(row["third_person"]), float(row["wrist"])))
            panels[condition, distribution] = []
            for phase in PHASES:
                episodes = [np.asarray(series) for (label, _, _), series in by_episode_phase.items() if label == phase]
                if not episodes:
                    panels[condition, distribution].append(None)
                    continue
                values = np.stack([episode[np.linspace(0, len(episode) - 1, 21).astype(int)] for episode in episodes])
                percentiles = np.percentile(values, [10, 50, 90], axis=0)
                panels[condition, distribution].append((percentiles, len(episodes)))
                for index in range(values.shape[1]):
                    for view, camera in enumerate(("third_person", "wrist")):
                        low, med, high = percentiles[:, index, view]
                        export.append(dict(distribution=distribution, condition=condition, phase=phase,
                                           phase_progress_pct=5 * index, camera=camera, episodes=len(episodes),
                                           p10=float(low), median=float(med), p90=float(high)))
    if export:
        write_csv(root / "gate_phase_curves.csv", export)
    return panels


def plot_gates(root, conditions):
    data = phase_data(root, conditions)
    fig, axes = plt.subplots(len(conditions), len(DISTRIBUTIONS), figsize=(10.5, 7.4), sharey=True,
                             layout="constrained", squeeze=False)
    handles = [plt.Line2D([], [], color=color, linewidth=2, label=name)
               for color, name in zip(PALETTE, ("Third-person", "Wrist"), strict=True)]
    bounds = [block[0] for panel in data.values() for block in panel if block is not None]
    lower = min(0.85, min(float(b.min()) for b in bounds)) if bounds else 0.85
    upper = max(1.15, max(float(b.max()) for b in bounds)) if bounds else 1.15
    buffer = (upper - lower) * 0.10
    for i, condition in enumerate(conditions):
        for j, distribution in enumerate(DISTRIBUTIONS):
            ax = axes[i, j]
            ax.axhline(1, color="0.55", linewidth=0.9, linestyle="--")
            for edge in range(1, 4):
                ax.axvline(edge, color="0.82", linewidth=0.7)
            for phase, series in enumerate(data[condition, distribution]):
                if series is None:
                    continue
                quantile, n = series
                x = np.linspace(phase, phase + 1, quantile.shape[1])
                for view, color in enumerate(PALETTE):
                    low, mid, high = quantile[:, :, view]
                    ax.fill_between(x, low, high, color=color, alpha=0.14, linewidth=0, step="post")
                    ax.step(x, mid, where="post", color=color, linewidth=1.7)
                ax.text(phase + 0.5, 0.03, f"n={n}", color="0.32", fontsize=8,
                        ha="center", va="bottom", transform=ax.get_xaxis_transform())
            ax.set_title(f"{distribution.capitalize()} · {ENGLISH_CONDITIONS[condition]}", fontsize=11, loc="left")
            ax.set_xlim(0, 4)
            ax.set_ylim(max(0, lower - buffer), min(2, upper + buffer))
            ax.set_xticks(np.arange(4) + 0.5, PHASE_LABELS, fontsize=8)
            if j == 0:
                ax.set_ylabel("Gate weight")
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Dynamic camera weights across the Lift task\nSuccessful episodes: median and 10th–90th percentile", fontsize=14)
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(root / "gate_phase_curves.png", dpi=175, bbox_inches="tight")
    plt.close(fig)
    return data


def plot_convergence(root, selection):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    screen = json.loads((root / "screening.json").read_text())
    for variant, color, label in zip(("original", "gated"), PALETTE, ("Original ACT", "Dynamic-gate ACT"), strict=True):
        rows = read_csv(root / variant / "training.csv")
        axes[0].plot([int(row["step"]) for row in rows], [float(row["l1"]) for row in rows], color=color, label=label)
        dev = selection["development"][variant]
        steps = list(map(int, dev))
        holds = [sum(data["hold_step"]["successes"] for data in dev[str(step)].values()) / 80 for step in steps]
        axes[1].plot(steps, holds, "o-", color=color, label=label)
        screen_dev = screen["scores"][variant]
        screened_steps = list(map(int, screen_dev))
        screen_holds = [sum(data["hold_step"]["successes"] for data in screen_dev[str(step)].values()) / 20
                        for step in screened_steps]
        axes[1].scatter(screened_steps, screen_holds, marker="x", color=color, alpha=0.65)
    axes[0].set(xlabel="Optimizer updates", ylabel="Mean action L1 (100-step windows)", title="Training reconstruction")
    axes[0].set_yscale("log")
    axes[1].set(xlabel="Optimizer updates", ylabel="Lift-and-hold success rate", ylim=(0, 1.03),
                title="Closed loop: screen ×, full development ●")
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(root / "convergence.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def hold_score(scores, variant, step, distribution):
    entry = scores[variant].get(str(step), {}).get(distribution)
    return f"{entry['hold_step']['successes']}/{entry['episodes']}" if entry else "—"


def report(root, protocol, comparison, selection):
    gates = plot_gates(root, protocol["test_conditions"])
    plot_convergence(root, selection)
    screening = json.loads((root / "screening.json").read_text())
    training = {variant: json.loads((root / variant / "training_summary.json").read_text())
                for variant in protocol["architectures"]}
    selected = selection["selected"]
    lines = ["# Lift 双视角动态门控 ACT", "", "## 训练与验证", "",
             "原版和门控版均从随机初始化训练至 10,000 次更新，使用同一批原始 200 条人类示范（9,666 帧）。"
             "缓存随原始 Parquet 的 SHA-256 清单一起校验。数据在 WSL 原生磁盘解码并以 uint8 存放，"
             "训练进程一次传入 GPU，逐批重用 ACT 的图像归一化及动作块边界掩码。", "",
             "两组使用种子 1000、每批 8 个样本、LeRobot ACT 的 AdamW 参数与 bf16 autocast。"
             "2.5k、5k、10k 的公共层初始参数哈希和累计样本序列哈希一致。模型每 20 个控制步预测一次，"
             "两路视觉特征在 Transformer 编码器入口处保留各自的空间位置。动态门控的输入为机械臂状态投影和两路视觉池化特征，"
             "用两倍 Softmax 令权重和为 2，初值严格为 (1, 1)。", "",
             f"原版 {training['original']['parameters']:,} 个可训练参数，用时 {training['original']['elapsed_s']/60:.2f} 分钟。"
             f"门控版 {training['gated']['parameters']:,} 个参数，用时 {training['gated']['elapsed_s']/60:.2f} 分钟。", "",
             "## 检查点与收敛", "",
             "| 阶段 | 步数 | 原版普通 | 原版扩大 | 门控普通 | 门控扩大 |", "|---|---:|---:|---:|---:|---:|"]
    for label, scores in (("快速筛选", screening["scores"]), ("完整开发集", selection["development"])):
        for step in protocol["checkpoints"]:
            cells = [hold_score(scores, variant, step, dist) for variant in protocol["architectures"] for dist in DISTRIBUTIONS]
            lines.append(f"| {label} | {step:,} | {' | '.join(cells)} |")
    lines.extend(["", f"盲测前锁定原版 {selected['original']['step']:,} 步、动态门控 {selected['gated']['step']:,} 步。"
                  "选择依据为完整开发集持续抬起次数，再比较共同成功初态的用时中位数，最后倾向更早的检查点。", "",
                  "![训练收敛与开发集表现](convergence.png)", "", "## 盲测和单视角遮挡", "",
                  "普通与扩大摆位各 100 个初态，两组架构和三个相机条件均逐局匹配初态哈希。"
                  "单相机遮挡在归一化前把选定相机的 RGB 帧置零，采用同一套控制器、终止规则和 20 Hz 控制频率。", "",
                  "| 摆位 | 相机条件 | 首次抬起 原版 → 门控 | 持续抬起 原版 → 门控 | 持续用时中位步数 原版 → 门控 | "
                  "共同成功步差 | 首抬救回 / 丢失 | 持续救回 / 丢失 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for dist, display in DISTRIBUTIONS.items():
        for condition, text in CONDITION_LABELS.items():
            result = comparison[dist][condition]
            original, gated = result["original"], result["gated"]
            first, hold = (result["gated_vs_original"][metric] for metric in ("first_lift_step", "hold_step"))
            lines.append(f"| {display} | {text} | {original['first_lift_step']['successes']} → {gated['first_lift_step']['successes']} | "
                         f"{original['hold_step']['successes']} → {gated['hold_step']['successes']} | "
                         f"{original['hold_step']['median_steps']} → {gated['hold_step']['median_steps']} | "
                         f"{hold['median_step_delta']} | {first['rescued']} / {first['lost']} | {hold['rescued']} / {hold['lost']} |")
    lines.extend(["", "每步 0.05 秒。共同成功步差以同一初态的门控步数减原版步数计算。"
                  "`comparison.json` 还记录各架构相对自身无遮挡条件的配对变化和精确 McNemar 检验。", "",
                  "## 四阶段门控曲线", "",
                  "图中按成功回合的靠近、对准、夹持、抬起保持四个阶段分别对齐，取横跨回合的中位数及 10–90 百分位。"
                  "靠近在末端距方块 60 mm 内结束，近处发出闭夹指令或检测到指部接触后进入夹持。"
                  "最后连续超过抬升阈值的 10 步属于抬起保持。"
                  "权重来自实际生成动作块的 20 步查询，查询间保留同一权重。各面板的 n 为对应阶段的成功轨迹数。", "",
                  "![两路相机门控权重](gate_phase_curves.png)", "",
                  "下表为无遮挡成功轨迹在各阶段中点的中位权重，格式为第三人称 / 腕部。", "",
                  "| 摆位 | 靠近 | 对准 | 夹持 | 抬起保持 |", "|---|---:|---:|---:|---:|"])
    for dist, label in DISTRIBUTIONS.items():
        weights = [f"{block[0][1, 10, 0]:.3f} / {block[0][1, 10, 1]:.3f}" if block is not None else "—"
                   for block in gates["clear", dist]]
        lines.append(f"| {label} | {' | '.join(weights)} |")
    lines.extend(["", "完整逐步数据位于 `test_gated_*/gate_trace.csv`，绘图数据为 `gate_phase_curves.csv`。", "",
                  "## 复现", "", "从 WSL 的 ACT_simple 根目录运行。输出目录和缓存目录使用新的路径。", "",
                  "```bash", "source ~/.venvs/final-pj-lift-augmentation/bin/activate",
                  "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1",
                  "export CUBLAS_WORKSPACE_CONFIG=:4096:8",
                  'cache="$HOME/lift_cache/dynamic_view_reproduction/panda_lift"',
                  'out=../dynamic_view_gate_reproduction', 'mkdir -p "$(dirname "$cache")" "$out"',
                  'cp -a Lift/data/panda_lift "$cache"',
                  '(cd Lift/data/panda_lift && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/dataset_sha256.txt"',
                  'manifest="$(realpath "$out/dataset_sha256.txt")"',
                  '(cd "$cache" && sha256sum --quiet -c "$manifest")', 'chmod -R a-w "$cache"',
                  'python Lift/experiments/dynamic_view_act.py smoke --cache "$cache"',
                  'for model in original gated; do',
                  '    python Lift/experiments/dynamic_view_act.py train --cache "$cache" --model "$model" --output "$out/$model"',
                  'done', 'python Lift/experiments/run_dynamic_view_study.py "$out" --workers 5', "```", ""])
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")
