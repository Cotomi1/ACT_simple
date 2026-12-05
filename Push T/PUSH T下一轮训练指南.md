# Push-T 下一轮训练指南

本轮分两组对照。**实验 A** 固定模型预测 100 步，用原权重比较执行 40、60、80 步；**实验 B** 让模型分别预测 40、60、80、100 步，固定执行 35 步。两组都使用原来的 50 Hz 控制和闭环成功标准。

## 先锁定当前基线

训练机在 MuJoCo 50 Hz 下用原 75k 权重完成了执行窗口对照。预测长度都是 100 步，仍使用俯视 RGB 和推头 XY。

| 执行窗口 | 开发集 2101–2130 | 独立盲测 3101–3150 | 盲测平均最终覆盖率 |
| --- | ---: | ---: | ---: |
| 25 步（0.5 秒） | 11/30 | 23/50（46%） | 58.4% |
| 35 步（0.7 秒） | 16/30 | 29/50（58%） | 61.1% |
| **40 步（0.8 秒）** | **16/30** | **29/50（58%）** | **65.7%** |
| 50 步（1.0 秒） | 12/30 | 23/50（46%） | 50.7% |

从 25 步切到 40 步，盲测净增 6 局，具体是 11 局转好、5 局退步。40 步在 **49/50** 局形成持续接触，仍有 **19 局持续接触后峰值低于 90%**，占 21 局失败的大部分。可配对的接触前换块跳变中位数仅从 **23.16 mm 降到 22.96 mm**。当前有依据把 **75k / 40 步** 作为基线。抖动是否改善继续看实际推头轨迹，下一轮训练优先解决接触后推进和重新接近。

35 步与 40 步各有 11 局解决了另一组的失败。50 步成功数和平均最终覆盖率都低于 40 步，较长窗口可能减少接触后的纠偏机会。60、80 步留作对照，40 步硬切换作为基线。这些数据来自历史评估，35 和 50 步是在已知的 `3101–3150` 上复测。[最新训练报告](https://github.com/Cotomi1/ACT_simple/blob/dfec55deb4c63413a392c83c88bd6cf6c899d594/Push%20T/Push-T-训练过程与结果.md#L126)

相机续训在开发集上未超过原 75k。本轮继续使用俯视 75k，完成推理对照后再决定是否训练。续训沿用 **528 条、312,242 帧**，暂缓采集示范。[相机续训对照](https://github.com/Cotomi1/ACT_simple/blob/dfec55deb4c63413a392c83c88bd6cf6c899d594/Push%20T/Push-T-训练过程与结果.md#L112)

## 1. 先定位接触后的失败

在训练机运行，当前目录是含 `Push T/` 的仓库根目录。以下命令读取 40 步盲测保存的 `results.csv` 和 `traces/seed_*.csv`。如果训练机用了不同输出路径，修改 `$oldFinal`。旧盲测用于定位已有失败，选模型使用第 2 节的新开发种子。

```powershell
$evalRoot = "Push T/outputs"
$oldFinal = Join-Path $evalRoot "eval_final_candidate_3101_3150"

$traceAudit = @'
import csv
import sys
from collections import Counter
from pathlib import Path

for name in sys.argv[1:]:
    folder = Path(name)
    counts = Counter()
    details = []
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as source:
        summaries = list(csv.DictReader(source))

    for row in summaries:
        seed = row["seed"]
        started = row["first_sustained_contact_s"]
        with (folder / "traces" / f"seed_{seed}.csv").open(encoding="utf-8-sig", newline="") as source:
            trace = list(csv.DictReader(source))
        post = [f for f in trace if float(f["time_s"]) >= float(started)] if started else []
        post_peak = max((float(f["coverage"]) for f in post), default=None)

        if row["success"] == "True":
            stage = "success"
        elif float(row["peak_coverage"]) >= 0.90:
            stage = "reached_90_without_hold"
        elif not started:
            stage = "brief_contact" if int(row["contact_steps"]) else "no_contact"
        elif post_peak >= 0.80:
            stage = "post_contact_80_to_90"
        else:
            stage = "post_contact_below_80"

        counts[stage] += 1
        details.append({
            "seed": seed,
            "stage": stage,
            "first_sustained_contact_s": started,
            "coverage_at_sustained_contact": post[0]["coverage"] if post else "",
            "post_contact_peak": post_peak,
            "post_contact_contact_fraction": sum(int(f["stick_t_contact"]) for f in post) / len(post) if post else None,
            "final_coverage": row["final_coverage"],
            "longest_goal_hold_s": row["longest_goal_hold_s"],
        })

    path = folder / "post_contact_diagnosis.csv"
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    print(folder, dict(counts))
    print(path)
'@
$traceAudit | python - "$oldFinal"
```

`post_contact_diagnosis.csv` 会列出首次持续接触时的覆盖率、此后的峰值以及接触控制步比例。各挑一局接触后高峰不足 80%、卡在 80%–90% 的失败，再看同一批布局上的成功回合。

- **很早碰到，覆盖率一直很低。** 对齐 `stick_t_contact`、`coverage`、`block_x_m`、`block_y_m` 和 `block_yaw_rad`。接触大段中断时检查离开后如何再接近；接触持续而覆盖率降或长期不变时检查平移和旋转方向。
- **接近目标后卡住或滑开。** 看最后几次推头路径和物体角度，区分平移尚未对准、角度偏差、推过头，以及覆盖率达标后未保持 0.5 秒。80% 只是诊断分档，成功规则仍是 90% 连续保持 0.5 秒。
- **接触前仍疑似抖动。** 用 `chunk_start` 对齐策略目标 `policy_*`、限幅命令 `command_*` 和实际推头 `tip_*`。检查首次持续接触前是否真的折返，并记录发生在换块后还是块内。单独的跳变中位数只反映动作接缝的目标变化。

## 2. 实验 A · 执行 40、60、80 步与跨块平滑

**模型仍预测 100 步。** `--action-steps` 表示执行前多少个控制步后重新读图。在 50 Hz 下，40、60、80 步分别是 **0.8、1.2、1.6 秒**。换块后，旧块还剩 **60、40、20 步**的预测。用 `--chunk-blend-steps 5 --chunk-blend-curve cosine` 融合换块后的前 5 个目标，每次过渡 0.1 秒。三个窗口留出的重叠都足够，过渡长度上限是 `min(执行步数, 100 - 执行步数)`。

### 平滑的输入和输出

换块后的第 `j` 步，取旧块的第 `执行步数 + j` 项和新块的第 `j` 项，索引从 0 开始。两项预测的是**同一仿真时刻**的绝对 XY。新块权重在 5 步内约为 **6.7%、25%、50%、75%、93.3%**，之后交给新块。融合后的 XY 仍由现有控制器限速并执行。第一块直接执行；每局重新开始时清空旧块。需要复现旧线性过渡时使用 `--chunk-blend-curve linear`；`--chunk-blend-steps 0` 为原硬切换。

ACT 论文的原版时序集成在每个控制步重新预测，使用指数权重融合所有当前时刻的预测。LeRobot 0.3.3 的内置实现要求 `n_action_steps=1`。本实验沿用「按同一时刻对齐」的原则，在固定窗口下只融合相邻两块。Real-Time Chunking 通过约束下一块的重叠前缀处理衔接，它的生成过程适用于流策略；这里直接融合 ACT 的 XY 预测。[ACT 论文](https://arxiv.org/abs/2304.13705) · [ACT 官方代码](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py) · [LeRobot 0.3.3 配置](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/configuration_act.py#L148) · [Real-Time Chunking 论文](https://arxiv.org/abs/2506.07339) · [作者代码](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)

### 在训练机跑六组对照

训练机使用 MuJoCo 3.14.0、LeRobot 0.3.3 和 CUDA。训练机以 GitHub `dfec55d` 或其后续版本为基础。运行这两组实验前，从项目本机的 `Push T/scripts/` 复制更新后的 `infer.py`、`evaluate.py` 和 `resize_act_chunk.py` 到训练机对应目录。各段命令从仓库根目录执行。以下保留原 75k 权重。每个执行窗口都跑一次硬切换和一次 5 步余弦过渡，使用相同的开发种子 **2201–2230**。

```powershell
$parent = "Push T/outputs/act_pusht_clean528_a_70k_to_90k_b32/checkpoints/075000"
$weights = Join-Path $parent "pretrained_model"
$devRoot = "Push T/outputs/pusht_blend_dev_2201_2230"

foreach ($execute in 40, 60, 80) {
    foreach ($blend in 0, 5) {
        $output = Join-Path $devRoot "exec${execute}_blend${blend}"
        python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps $execute --chunk-blend-steps $blend --chunk-blend-curve cosine --seeds 2201 2230 --output "$output"
        if ($LASTEXITCODE -ne 0) { throw "评估失败，检查 $weights 和 $output" }
    }
}
```

每组写出 `results.csv` 和每局 `traces/seed_*.csv`。已有同设置和同种子的硬切换轨迹时可复用来分析；新版 `results.csv` 会额外计算实际命令和推头指标，若需要完整的数值对照可以用新版复跑。重跑请使用新输出目录。只想看一局时可运行：

```powershell
python "Push T/scripts/infer.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 60 --chunk-blend-steps 5 --chunk-blend-curve cosine --seed 2201 --trace "Push T/outputs/exec60_blend5_seed2201.csv"
```

**同窗口先比平滑开关，同平滑设置再比窗口长度。** 重点看成功数、同种子得失、首次持续接触、接触后峰值低于 90% 的局数。轨迹里依次对照 `policy_*`、`setpoint_*`、`command_*`、`tip_*`，对应模型原目标、融合目标、限幅命令和实测推头。汇总中的 `pre_contact_boundary_p95_mm` 衡量模型原目标跳变，`pre_contact_setpoint_boundary_p95_mm` 衡量融合后的跳变，`pre_contact_tip_d2_p95_mm` 衡量实际轨迹相邻位移的变化。接触前没发生换块时，边界指标为空。还要抽查 `chunk_start` 后前 6 步，确认跳变没有只是移到过渡末端。

如果 60 或 80 步平滑后跳变更小，却更多把 T 推过头或丢失接触，优先保留成功率更高的 40 步组。同窗口平滑能减少实际折返、且持续接触后的成功表现有改善时，再锁定方案进入盲测。

## 3. 实验 B · 模型预测 40、60、80 步

预测长度改变后，训练数据的未来动作标签长度也随之改变，ACT 解码器的学习查询数与 VAE 的位置编码长度也要对应调整。`resize_act_chunk.py` 从原 75k 保留所需的前缀查询、生成目标长度的 VAE 位置编码，其余模型权重和归一化参数按原值载入。随后通过 `train.py --init-from` 用新优化器微调。这样可以复用已学到的视觉与控制能力，并适配新的预测任务。四组均使用此初始化流程，其中 **预测 100 步**是等预算对照。改变预测长度后，前面几步的预测也可能因注意力上下文变化而改变。

保持执行 **35 步**和 **5 步余弦过渡**。预测 40 步的组还剩 5 步旧预测，其他组也能用相同过渡。四组均使用原俯视清洗集、batch size 32 和同样的初始优化器设置，先各微调 **2,500 步**。计数从 0 开始，第一份对照权重在 `checkpoints/002500/pretrained_model`。下面沿用第 2 节设定的原 75k `$weights` 路径。

```powershell
$trainData = "Push T/data/training/all_sources_yueduduo_clean"
$initRoot = "Push T/outputs/pusht_prediction_init"
$trainRoot = "Push T/outputs/pusht_prediction_b32"
$predictionDev = "Push T/outputs/pusht_prediction_dev_2201_2230"

foreach ($predict in 40, 60, 80, 100) {
    $init = Join-Path $initRoot "pred$predict"
    $run = Join-Path $trainRoot "pred$predict"
    python "Push T/scripts/resize_act_chunk.py" --checkpoint "$weights" --output "$init" --chunk-size $predict --action-steps 35
    if ($LASTEXITCODE -ne 0) { throw "初始化失败，预测步数 $predict" }
    python "Push T/scripts/train.py" --init-from "$init" --checkpoint-fps 50 --dataset "$trainData" --output "$run" --device cuda --batch-size 32 --steps 2500 --save-freq 2500
    if ($LASTEXITCODE -ne 0) { throw "训练失败，预测步数 $predict" }
    $model = Join-Path $run "checkpoints/002500/pretrained_model"
    $output = Join-Path $predictionDev "pred${predict}_exec35_blend5"
    python "Push T/scripts/evaluate.py" --checkpoint "$model" --device cuda --fps 50 --action-steps 35 --chunk-blend-steps 5 --chunk-blend-curve cosine --seeds 2201 2230 --output "$output"
    if ($LASTEXITCODE -ne 0) { throw "评估失败，预测步数 $predict" }
}
```

训练日志应打印 40、60、80、100 各自的预测长度，`results.csv` 的 `prediction_steps` 与之相同，`action_steps` 均为 35。解读 B 组时，以同样微调的 `100/35/5` 作为长度对照。A 和 B 各自选出候选后再比较整体闭环效果；这时的差异包含训练和执行设置。需要单独确认 B 中入选权重对平滑是否敏感时，可给入选模型和 B 组 100 步对照各补跑一组同种子的硬切换。

## 4. 需要再训时，试接触后阶段重采样

如果复评仍以接触后失败为主，首选改数据采样比例，复用现有示范和 ACT。相比再延长一次均匀续训，这组实验检验一个明确问题：让策略多学习示范中**已经碰到 T，但还需要继续推、转向或重新接近**的时段，能否减少同类闭环失败。

### 数据和采样器

1. 从原清洗集的 `meta/source_episodes.json` 按清单顺序找到 528 条 HDF5。用同一 MuJoCo 场景恢复每帧 `state`，按 `infer.py` 的推杆和 T 块 geom 配对判定有效接触。连续 3 个控制步接触时，取第一个为该示范的首次持续接触。记录该时刻至首次达到 90% 覆盖率之前的起始帧。这里包含接触后的短暂脱离和重新接近。没有这一阶段的示范中，每帧的采样权重仍为 1.0。
2. 用 `episode_index` 和 `frame_index` 对齐训练样本，沿用原动作块的截断及填充。统计各阶段帧数，抽查恢复画面和 HDF5 的 `coverage`，再确认样本总数仍为 **312,242**。仿真接触和覆盖率只用于离线标注及评估，ACT 仍使用俯视 RGB 和推头 XY。
3. 两组走同一个训练入口和采样器。可用 PyTorch `WeightedRandomSampler`，启用有放回抽样，DataLoader 关闭 `shuffle`。A 组所有起始帧权重 **1.0**；B 组只有上述阶段权重 **1.5**，其余 **1.0**。记录两组实际抽到的接触后比例。每个样本仍是原始观测和同一段动作标签。

**此步骤需要在训练机新增阶段标注和采样入口。** 仓库现有 `train.py` 支持续训，尚无阶段权重参数。提交给训练机 agent 实现时，两组共用同一个采样器，以权重作为唯一实验变量。

### 续训和停训条件

| 项目 | A、B 两组共同设置 |
| --- | --- |
| 起点 | 原 `075000`，恢复同一权重和优化器状态 |
| 数据和模型 | 同一 528 条俯视示范、ACT、50 Hz、预测 100 步 |
| 预算 | RTX 5090，batch 32，先追加 2,500 步，累计到 **77,500** |
| 首次评估 | `2201–2230`，两组都用 **执行 40 步** |
| 通过初筛 | B 组较 A 组提高闭环成功数，且更少卡在持续接触后未达标。同时比较原 75k / 40 步 |
| 后续预算 | 有上述改善再追加 2,500 步，累计至 80k；同批种子复核并决定入选权重 |

完整 checkpoint 缺少优化器状态时，A、B 两组都从 75k 模型权重微调，共用同样的新优化器配置。这样计数为 2,500 和 5,000。评估时用 `--action-steps 40`，训练的默认执行长度可继续沿用 75k 保存的 25，预测长度保持 100。

若重采样只改变训练损失，闭环推行没有改善，保留原 75k / 40 步。重点复核低覆盖率失败时的块体角度、接触位置与推杆方向，在 528 条成功示范中能否找到相近状态。如果相近状态充足，再决定是否进一步细化重采样；如果缺少相近状态，当前方案能改善的范围受示范覆盖限制。

## 5. 用新 50 局验收

选型完成后锁定 checkpoint、执行窗口、平滑长度和曲线。新盲测用 **3201–3250**，同时比较 **原 75k、40 步硬切换**和入选方案；两者相同时跑一遍即可。沿用 **40 秒内达到 90% 覆盖率并保持 0.5 秒**。下方示例为 40 步加 5 步余弦融合，按开发集入选设置改参数。

```powershell
$bestWeights = $weights
$bestExec = 40
$bestBlend = 5
$bestCurve = "cosine"
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 40 --chunk-blend-steps 0 --seeds 3201 3250 --output "Push T/outputs/pusht_next_final_base_3201_3250"
python "Push T/scripts/evaluate.py" --checkpoint "$bestWeights" --device cuda --fps 50 --action-steps $bestExec --chunk-blend-steps $bestBlend --chunk-blend-curve $bestCurve --seeds 3201 3250 --output "Push T/outputs/pusht_next_final_candidate_3201_3250"
```

实际完成 **35/50** 才达到本轮的 70% 验收目标。报告成功数、Wilson 95% 区间、同种子得失、持续接触后未达标局数和平均最终覆盖率。历史 29/50 与新盲测分别保留。
