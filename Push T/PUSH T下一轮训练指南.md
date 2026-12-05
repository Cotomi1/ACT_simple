# Push-T 下一轮训练指南

按训练机最新报告 `ab80be6` 接续。**A、B、接触后重采样和第一次新盲测均已完成。下一轮先补实验 C，直接用 B 组已训练的 60、80 步预测权重。** 保留 LeRobot ACT、原俯视输入、50 Hz 控制。每局最多 40 秒，覆盖率达到 90% 并连续保持 0.5 秒计成功。[最新训练报告](https://github.com/Cotomi1/ACT_simple/blob/ab80be6dc7d50c8ee4f8075d0baea85e08ac3185/Push%20T/Push-T-训练过程与结果.md#L145)

## 已完成的设置

| 实验 | 已报告结果 | 下一轮决策 |
| --- | --- | --- |
| A · 原 75k，固定预测 100 步 | 执行 40、60、80 步，硬切换分别 **16/30、8/30、10/30**；5 步余弦分别 **13/30、10/30、6/30** | 保留原 75k、40 步硬切换为基线，复用 A 组的 30 局结果 |
| B · 预测长度 | 40、60、80、100 步各微调 2,500 步，执行 35 步、5 步余弦，依次 **13/30、15/30、15/30、9/30** | 60、80 步权重是实验 C 的输入，复用 B 组各自的 35 步余弦结果 |
| 接触后重采样 | 等权 **12/30**，接触后 1.5 倍权重 **11/30**，平均最终覆盖率从 **56.2% 降到 45.8%** | 保留已训权重和日志，先完成推理对照 |
| 盲测 `3201–3250` | 原 75k、预测 100、执行 40、硬切换 **28/50（56%）**，平均最终覆盖率 **67.1%** | 记为已完成的独立结果。若选到新候选，下次用另一批未见种子 |

A 组的 40 步设置加余弦后，换块首步目标位移 P95 从 **32.33 mm 降到 7.09 mm**，成功少了 3 局。新盲测的 22 局失败中，**20 局已经持续接触但峰值低于 90%**。本轮需要同时记录实际推头折返和接触后的推进，最终按闭环成功数选方案。[A/B 与盲测明细](https://github.com/Cotomi1/ACT_simple/blob/ab80be6dc7d50c8ee4f8075d0baea85e08ac3185/Push%20T/Push-T-训练过程与结果.md#L153)

## 交给训练机 Codex 的执行要求

1. 先定位训练机报告中的 `ACT/outputs/pusht_github_939b5c7_test/`。在 `prediction_train/` 下查找**实验 B 的 `002500/pretrained_model`**，读 `config.json` 确认 `chunk_size` 分别为 **60、80**、默认执行窗口为 **35**。同时找到对应的 B 组余弦 `results.csv`、`traces/`，以及 A 组 `75k / 40 步硬切换` 的开发集结果。训练机的实际目录名以保存的产物为准。记录两份模型路径与 `model.safetensors` 的 SHA-256，方便以后核对。
2. 同步到包含本指南的 GitHub 提交，在该版本的独立工作目录里运行。核对 `python "Push T/scripts/evaluate.py" --help` 同时出现 `--chunk-ensemble-coeff` 与 `--temporal-ensemble-coeff`。两种模式随仓库的推理和评估脚本一起提供，训练机已有实验脚本独立保留。[推理脚本](scripts/infer.py) · [批量评估脚本](scripts/evaluate.py)
3. 先检查是否已有 C 的完整结果。用权重来源、预测长度、执行窗口、融合系数、相机场景和种子逐项核对。开发集每组应覆盖 **2201–2230**，每个种子一行，并有对应轨迹。复用匹配的结果，执行缺项。已有目录不完整时保留原产物，用新目录补跑缺失种子。缺 B 权重时先检查同次运行的保存目录或备份，并报告具体缺项。
4. 用同一 CUDA 设备、相机场景和成功判据完成下面的对照。每组保存 `results.csv`、`traces/`、实际命令和耗时。先报运行中断或数据路径错误，再继续能独立执行的组。当前任务以评估为主，B 权重齐全时直接跳过训练。

历史训练的参数与复现命令保存在 [实验 A/B 原指南](https://github.com/Cotomi1/ACT_simple/blob/939b5c75ceda6c0f543f0021fa5138b1fddcf533/Push%20T/PUSH%20T%E4%B8%8B%E4%B8%80%E8%BD%AE%E8%AE%AD%E7%BB%83%E6%8C%87%E5%8D%97.md)。训练机实际代码与产物索引见 [报告末尾](https://github.com/Cotomi1/ACT_simple/blob/ab80be6dc7d50c8ee4f8075d0baea85e08ac3185/Push%20T/Push-T-训练过程与结果.md#L230)。

## 未完成的实验 C

| 顺序 | 预测步数 | 执行步数 | 融合 | 组数与比较对象 |
| --- | --- | ---: | --- | --- |
| 1 | 60、80 | **35** | 固定窗口指数集成 `0.01` | 2 组。各自与 B 中同一权重、执行 35 步、5 步余弦的结果配对 |
| 2 | 60、80 | **20、40** | 固定窗口指数集成 `0.01` | 4 组。在同一权重和融合规则下比较执行窗口 |
| 3 | 60、80 | **1** | 原版 ACT 逐步时序集成 `0.01` | 2 组。作为每步重新预测的参照 |
| 按需补充 | 60、80 | **1** | 直接执行当次预测的第一个动作 | 2 组。用来分辨逐步组的收益来自频繁读图还是指数融合 |

**固定窗口集成**每 20、35 或 40 步重新预测，每个控制步对齐历史块中覆盖当前时刻的 XY，以指数权重融合。执行 20 步每 0.4 秒更新一次，60/20、80/20 最多分别同时利用 3、4 个块。**原版 ACT** 每步重新预测、执行 1 步。比较原版与固定窗口时，差异也包含重新预测频率。对照 B 与固定窗口 35 步时，差异来自融合规则和使用历史预测的时段。[ACT 论文](https://arxiv.org/abs/2304.13705) · [LeRobot 0.3.3 实现](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/modeling_act.py#L180)

### 固定窗口的六组命令

在训练机 PowerShell 从用于评估的仓库根目录运行。先把路径替换为实际值。模型路径指向含 `config.json`、`model.safetensors` 的 **2,500 步权重目录**。

```powershell
$experimentRoot = "D:/实际路径/ACT/outputs/pusht_github_939b5c7_test"
$models = @{
    60 = "D:/实际路径/60步组/checkpoints/002500/pretrained_model"
    80 = "D:/实际路径/80步组/checkpoints/002500/pretrained_model"
}
$outRoot = Join-Path $experimentRoot "ensemble_dev_2201_2230"

foreach ($execute in 35, 20, 40) {
    foreach ($predict in 60, 80) {
        $model = $models[$predict]
        $output = Join-Path $outRoot "pred${predict}_exec${execute}_exp001"
        python "Push T/scripts/evaluate.py" --checkpoint "$model" --device cuda --fps 50 --action-steps $execute --chunk-ensemble-coeff 0.01 --seeds 2201 2230 --output "$output"
        if ($LASTEXITCODE -ne 0) { throw "评估失败，检查 $model 和 $output" }
    }
}
```

上面的循环展示完整矩阵。调度前按已有结果裁掉已完成项，补跑时换新输出目录并用 `--seeds FIRST LAST` 选择缺失的连续区间。场景样例沿用 A、B 的 HDF5。若旧评估指定了 `--episode` 或 `--source`，给全部新组传入相同参数。每组结果核对 `prediction_steps`、`action_steps`、`chunk_ensemble_coeff=0.01`，确认逐局种子齐全。

### 原版逐步集成的两组命令

使用同一组模型和种子。每步执行一次模型前向，计算量明显大于 35 步窗口。可先在独立目录跑 3 个种子估算耗时，再补齐 30 个种子。每行 `action_steps` 应为 **1**、`temporal_ensemble_coeff` 应为 **0.01**。

```powershell
foreach ($predict in 60, 80) {
    $model = $models[$predict]
    $output = Join-Path $outRoot "pred${predict}_exec1_original001"
    python "Push T/scripts/evaluate.py" --checkpoint "$model" --device cuda --fps 50 --temporal-ensemble-coeff 0.01 --seeds 2201 2230 --output "$output"
    if ($LASTEXITCODE -ne 0) { throw "原版集成评估失败，检查 $model 和 $output" }
}
```

如果需要单独说明逐步指数融合的收益，对同一权重与种子，另跑 `--action-steps 1` 的直接执行组，使用独立输出目录。

## 算结果、选方案

每组记录成功数、平均最终覆盖率、首次持续接触时间、**持续接触后峰值仍低于 90% 的局数**，以及实际推头指标 `pre_contact_tip_d2_p95_mm`。缺少某种事件的回合按对应的失败阶段统计。统一按种子配对，报告 **新救回几局、丢掉几局**。逐步集成每步都有 `chunk_start`，与固定窗口比较时使用同口径的实际推头指标和闭环结果。

- 第一轮比较 **C 60/35 与 B 60/35、C 80/35 与 B 80/35**。然后比较同一权重的 C 组 20、35、40 步。保留 A 的 **16/30** 原 75k 基线作最终开发集参照。
- 当成功数持平时，结合平均最终覆盖率、接触后失败数和真实推头轨迹判断。若新方案只压低模型或命令的换块跳变，仍以原 75k、40 步硬切换为基线。
- 若 C 组仍以接触后推不到位为主，选高覆盖率卡住和早期推偏的代表种子。用 `stick_t_contact`、`coverage`、`block_yaw_rad`、`tip_*` 和 `setpoint_*` 对比成功与失败轨迹，确认问题最早从哪次推行开始。1.5 倍的接触后广泛加权已经测过，下一轮数据实验应基于查到的具体失败阶段。

训练机 Codex 最终给出一张表，逐组列出 **checkpoint、预测、执行、融合、成功数/30、平均最终覆盖率、接触后未达标数、真实推头抖动指标**。保存与 B 和 A 的逐种子得失表、结果目录、模型哈希及完整命令。回传 `results.csv`、配对汇总和有代表性的 `traces/seed_*.csv`。

### B 组 100/35 成功率下降，归因待验证

同为预测 100 步、执行 35 步，原 75k 硬切换在 `2101–2130` 成功 **16/30**、在 `3101–3150` 成功 **29/50**。B 组从原 75k 用新优化器微调 2,500 步，使用 5 步余弦融合，在 `2201–2230` 成功 **9/30**。两轮同时改变了模型权重、融合设置和种子，归因留待同种子对照。[训练报告](https://github.com/Cotomi1/ACT_simple/blob/ab80be6dc7d50c8ee4f8075d0baea85e08ac3185/Push%20T/Push-T-训练过程与结果.md#L165)

需要查明原因时，在 `2201–2230` 上固定预测 100、执行 35，比较原 75k 与 B 组预测 100 步权重在硬切换、5 步余弦下的结果。复用 B 组余弦的 9/30，补另外三组推理即可。

## 有新候选时再做独立盲测

锁定候选权重、预测长度、执行窗口和融合规则后，用 **3301–3350** 上的同一批种子配对测试新候选与原 **75k / 100 预测 / 40 执行 / 硬切换**。若日志显示这批种子已用于选型，先另选一段尚未用过的连续 50 个种子。沿用 40 秒、90%、保持 0.5 秒和 **35/50（70%）** 验收线。

如果本轮仍选原 75k，沿用已完成的 **28/50（56%）** 作为最新独立结果。`3101–3150` 的历史 **29/50（58%）** 与 `3201–3250` 的 **28/50** 分开报告。正式答复标明已完成与缺失的组，给出实际测到的结果和产物路径。
