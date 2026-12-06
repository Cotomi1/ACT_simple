# Push-T ACT 训练指南

## 当前训练入口

新训练默认读取 `Push T/data/training/all_sources_yueduduo`，共 **522 条、307,782 帧、50 Hz**。五套公开配方均排除了自采回合。旧 528／529 条结果用于复盘。第一份纯外部基线从头训练 ACT，RTX 5090、batch **32**、预测 **100 步**，以执行 **40 步**硬切换评估。训练到 **100,000 步**，每 **10,000 步**存一次。

在训练机的干净仓库检出最新 `main`。仅下载主训练集和默认仿真场景。已在训练机留存的旧 checkpoint 可以复用作推理对照，训练机先核对权重和数据的版本。

```powershell
git lfs pull --include="Push T/data/training/all_sources_yueduduo/**,Push T/Panda-MuJoCo-PushT/examples/episode_000000.hdf5" --exclude=""
conda activate act-pusht
$data = 'Push T/data/training/all_sources_yueduduo'
python -c "import json,sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/'meta/info.json').read_text()); s=json.loads((p/'meta/source_episodes.json').read_text()); assert (m['fps'],m['total_episodes'],m['total_frames'])==(50,522,307782); assert len(s)==522 and all('self_collected' not in x['raw_path'] for x in s); assert (p/'data/chunk-000/episode_000000.parquet').open('rb').read(4)==b'PAR1'; print('522 external episodes / 307782 frames / 50 Hz')" $data
python "Push T/scripts/train.py" --dataset $data --output "Push T/outputs/act_external522_b32_100k" --steps 100000 --save-freq 10000 --batch-size 32 --chunk-size 100 --action-steps 40 --device cuda
$root = 'Push T/outputs/act_external522_b32_100k'
foreach ($step in '070000','080000','090000','100000') {
    python "Push T/scripts/evaluate.py" --checkpoint "$root/checkpoints/$step/pretrained_model" --device cuda --fps 50 --action-steps 40 --seeds 3401 3460 --output "$root/eval_${step}_3401_3460"
}
```

环境安装见本文历史命令中的训练机准备部分。阶段顺序、失败案例、控制频率和最终盲测见[下一轮实验方案](Push-T-失败复盘与实验方案.md)。开跑时记录代码提交、数据来源清单、权重、场景哈希和训练随机种子。首轮使用 LeRobot 0.3.3 默认种子 1000。旧的 75k 除了权重还包含旧数据的归一化等训练状态。如果要做短期迁移对照，单列一组并记录初始化来源。

## 历史记录和旧命令

以下步骤对应已完成的 528 条旧数据实验，并入此处为历史复现。当前新训练按上面的 522 条入口和下一轮实验方案执行。

旧数据版的 A/B、接触后重采样、实验 C 和阶段 0 机制验证已完成。现在从本页开头的 522 条基线开始，接续预测长度、执行窗口和系数 `-1` 的新数据对照。[剩余任务与命令](PUSH%20T下一轮训练指南.md)

## 已完成的训练与下一轮目标

上一轮用 528 条清洗示范从 70k 续训到 90k。在验证集 `2001–2020` 上，75k、80k、85k、90k 分别成功 **12、11、4、10 局（各 20 局）**。75k 的成功数最高，80k 的平均最终覆盖率更高，可保留作备选。下一轮从 **75k** 开始，使用现有示范和 LeRobot ACT，先测动作执行窗口，再测视角续训。验收目标是在新布局上成功 **35/50（70%）**。[训练过程与结果](Push-T-训练过程与结果.md)

在历史独立测试 `3001–3050` 上，70k 到 75k 从 **16/50（32%）** 提升到 **21/50（42%）**。其中 11 局由失败变成功，6 局由成功变失败。新增的 11 局在 70k 时都已持续接触 T，主要变化发生在接触之后。75k 的失败分布如下，按原始逐局 CSV 统计。

| 75k 失败阶段 | 局数 | 优先检查 |
| --- | ---: | --- |
| 全程无接触 | 2 | `3041`、`3050` 的执行块切换、推头是否折返 |
| 有接触但未持续 | 5 | 推头首次碰到哪条边，是否立即离开 |
| 持续接触但峰值低于 90% | 22 | 其中 9 局峰值在 80%–90%，12 局低于 50%。分别看最后一推和触块后的推行方向 |

即使把前两类 7 局都挽救，这批布局也只有 **28/50（56%）**。因此，执行窗口实验重点看能否更顺利地接触，视角续训还要看**形成持续接触后，到达 90% 并保持住的局数**。上述结果是原续训实验，本轮的 25/40 步对照和换视角续训仍待实测。

| 项目 | 本轮设置 |
| --- | --- |
| 环境 | Panda + MuJoCo 3.14.0，控制频率 50 Hz |
| ACT 输入 | 单帧 96×96 RGB、推头当前 XY，单位为米 |
| ACT 输出 | 100 个推头绝对目标 XY |
| 续训数据 | `all_sources_yueduduo_clean`，528 条 / 312,242 帧 |
| 续训预算 | RTX 5090，batch size 32，从 75k 追加 5,000 步 |
| 验证和盲测 | `2101–2130` 选方案，`3101–3150` 最终评估 |
| 成功判定 | 40 秒内覆盖率达到 90%，连续维持 0.5 秒 |

## 1. 在训练机准备代码和权重

以下命令用 PowerShell，在 Git 仓库根目录执行。保留训练机已有的清洗集、`outputs/` 中的 checkpoint 和历史评估。路径按实际保存位置修改。已有训练环境时可跳过安装，先运行 CUDA 检查。

```powershell
git pull --ff-only
git lfs pull --include="Push T/Panda-MuJoCo-PushT/examples/**" --exclude=""

conda create -n act-pusht python=3.10 pip -y
conda activate act-pusht
python -m pip install -r "Push T/requirements.txt"
python -m pip check
nvidia-smi
python -c "import mujoco, torch; assert mujoco.__version__=='3.14.0'; assert torch.cuda.is_available(); print(mujoco.__version__, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
```

预期 PyTorch 为 `2.7.1+cu128`，GPU 为 RTX 5090，最后的 CUDA 运算输出 `8.0`。Linux 无桌面时，使用训练机原有的 MuJoCo EGL 配置。下面的 Python 命令也可以在 Bash 中运行，变量需按 Bash 语法赋值和引用。

如果训练机的实验版脚本有本地改动，另开一个 Git 工作树运行本轮公开脚本。把以下数据和权重变量设成指向原目录的绝对路径。

```powershell
$parent = "Push T/outputs/act_pusht_clean528_a_70k_to_90k_b32/checkpoints/075000"
$weights = Join-Path $parent "pretrained_model"
$dev25 = "Push T/outputs/eval_75k_dev_exec25"
$dev40 = "Push T/outputs/eval_75k_dev_exec40"
$baseData = "Push T/data/training/all_sources_yueduduo_clean"
$cornerData = "Push T/data/training/clean528_corner_left"
$runA = "Push T/outputs/act_75k_overhead_to_80k_b32"
$runB = "Push T/outputs/act_75k_corner_left_to_80k_b32"

if (!(Test-Path -LiteralPath (Join-Path $weights "model.safetensors"))) {
    throw "请把 parent 改成实际的 075000 checkpoint 路径"
}
python -c "import json,sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/'meta/info.json').read_text()); actual=(m['fps'],m['total_episodes'],m['total_frames']); print(actual); assert actual==(50,528,312242)" "$baseData"
```

GitHub 上的 `all_sources_yueduduo` 发布版有 **529 条、312,949 帧**。本轮使用原训练机的 528 条版本，训练记录显示它剔除了 707 帧的自采 `episode_000006.hdf5`。权重、原训练输出和本轮生成的双视角训练集都保存在训练机。

## 2. 用 75k 权重比较执行窗口

25 步和 40 步分别执行 0.5 秒和 0.8 秒，再读新画面预测动作。两组加载同一个 checkpoint，每次仍预测 100 步，使用硬切换。`--action-steps` 只影响本次评估。

```powershell
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 25 --seeds 2101 2130 --output "$dev25"
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 40 --seeds 2101 2130 --output "$dev40"
```

每次评估写出 `results.csv` 和每局的 `traces/seed_*.csv`。按种子配对看成功次数与得失局，再看以下指标。覆盖率列为 0–1，`first_sustained_contact_s` 以连续 3 个控制步接触为准。覆盖率达到 90% 之后的保持时间仍按 0.5 秒判定。

- **接触前折返**。对比 `pre_contact_boundary_p95_mm` 与块内跳变。沿 `chunk_start` 同时检查 `policy_*`、限幅后的 `command_*` 和实际 `tip_*`，确认策略目标反向是否带来了推头折返。这个新指标衡量换块时的策略目标跳变，旧 CSV 的 `pre_contact_tip_d2_p95_mm` 衡量接触前实际推头轨迹的二阶差分，两者的数值含义不同。
- **接触后的进展**。对照 `first_sustained_contact_s` 之后的 `coverage`、`block_yaw_rad` 和 `stick_t_contact`。持续接触后覆盖率始终偏低，看推行方向和接触边是否合适。峰值接近 90% 或覆盖率一度达标后又下降时，看最后几次推行以及 `longest_goal_hold_s`。
- **窗口选择**。用同种子成功数、得失局和最终覆盖率选择。40 步只减少跳变、且闭环结果与 25 步相近时，保留 25 步作默认，40 步作诊断对照。两个窗口都经常在换块处折返时，可另试在 15–40 步间选低速切换点。[PACE 动作块调度思路](https://arxiv.org/abs/2606.00537)

### 对照同种子的失败阶段

以下函数直接读取新版评估脚本生成的 `results.csv`。先比较各阶段的转移次数，再找改善和退化的种子。结果中的覆盖率变化以百分点计。第 3 节的相机对照和第 4 节的盲测也用同一个函数。

```powershell
function Get-PushTOutcome($row) {
    if ($row.success -eq "True") { return "success" }
    if (!$row.first_contact_s) { return "no_contact" }
    if (!$row.first_sustained_contact_s) { return "brief_contact" }
    if ([double]$row.peak_coverage -ge 0.90) { return "goal_without_hold" }
    return "sustained_below_goal"
}

function Compare-PushTRuns($baselineDir, $candidateDir) {
    $baseline = @(Import-Csv -LiteralPath (Join-Path $baselineDir "results.csv"))
    $candidate = @(Import-Csv -LiteralPath (Join-Path $candidateDir "results.csv"))
    if ($baseline.Count -eq 0 -or $baseline.Count -ne $candidate.Count -or
        (Compare-Object ($baseline.seed | Sort-Object) ($candidate.seed | Sort-Object))) {
        throw "两组评估需要使用相同的种子"
    }
    $bySeed = @{}
    foreach ($row in $baseline) { $bySeed.Add($row.seed, $row) }
    foreach ($row in $candidate) {
        $old = $bySeed[$row.seed]
        [pscustomobject]@{
            Seed = [int]$row.seed
            Before = Get-PushTOutcome $old
            After = Get-PushTOutcome $row
            PeakChangePp = [math]::Round(100 * ([double]$row.peak_coverage - [double]$old.peak_coverage), 1)
            FinalChangePp = [math]::Round(100 * ([double]$row.final_coverage - [double]$old.final_coverage), 1)
        }
    }
}

$paired = Compare-PushTRuns "$dev25" "$dev40"
$paired | Group-Object Before, After | Select-Object Count, Name
$paired | Where-Object { $_.Before -ne $_.After } | Format-Table -AutoSize
```

如果训练机保留了原续训的 `080000`，可以在同一批 `2101–2130` 用执行 25 步评估一次，作为备选权重。相机对照仍从同一个 75k 开始，保证两组训练起点一致。如果只调整窗口就已在开发集达到 **21/30**，可以先锁定该方案进入第 4 节；开发集结果用于选型，70% 目标由独立盲测验收。

## 3. 重渲染已有示范并做续训对照

默认 `overhead` 在首次接触附近有时会被 Panda 手臂遮住。B 组使用同一个场景的 `corner_left` 相机，从原 HDF5 的每帧仿真状态直接渲染。转换器按原 **528 条清洗集的来源清单**读取 HDF5，并将每条的推头坐标、目标动作与原 Parquet 逐帧核对。新数据和 checkpoint 都会记录实际相机及参数，评估脚本据此渲染。保存的 ACT 图像键沿用 `observation.images.overhead`，使旧权重和归一化缓冲区可以继续使用。

```powershell
git lfs pull --include="Push T/data/panda_mujoco/**,Push T/data/self_collected/**,Push T/data/maniskill_processed/**,Push T/data/isaac_lab_processed/**,Push T/data/yueduduo_isaac_processed/**" --exclude=""
python "Push T/scripts/data.py" --rerender-from "$baseData" --camera corner_left --fps 50 --output "$cornerData"
```

转换成功应打印 **528 episodes and 312242 frames at 50 Hz**。如原始 HDF5 保存在另一个 checkout 或硬盘，用 `--recordings-root "D:/备份/ACT_simple/Push T"` 指向包含 `data/` 的 Push T 目录。同一条缺失时先检查原清洗集 `meta/source_episodes.json` 的路径和 Git LFS 下载。重渲染已有画面需要 HDF5 中的状态，单独一份 Parquet 只有图像与训练标签。

如果训练机使用了稀疏检出，在下载 HDF5 前先把这些目录加入工作树。普通克隆直接运行上面的下载命令。

```powershell
git sparse-checkout add "Push T/data/panda_mujoco" "Push T/data/self_collected" "Push T/data/maniskill_processed" "Push T/data/isaac_lab_processed" "Push T/data/yueduduo_isaac_processed"
```

A 组使用已有俯视训练集，B 组使用重渲染训练集。两组从同一个 `075000` 恢复模型和优化器，使用不同输出目录，累计目标均为 80k。

```powershell
python "Push T/scripts/train.py" --resume "$parent" --checkpoint-fps 50 --dataset "$baseData" --output "$runA" --steps 80000 --save-freq 2500 --batch-size 32 --device cuda
python "Push T/scripts/train.py" --resume "$parent" --checkpoint-fps 50 --dataset "$cornerData" --output "$runB" --steps 80000 --save-freq 2500 --batch-size 32 --device cuda
```

日志应显示从 **75000 到 80000**，动作配置 **100/25**，两组相机分别为 `overhead` 和 `corner_left`。两组均保存 `checkpoints/077500/` 和 `checkpoints/080000/`。公开脚本的命令可直接运行，历史实验使用的 `--fast-data` 属于训练机的实验版。

如果仅保留了 `pretrained_model/`，这两组都改用 `--init-from "$weights" --checkpoint-fps 50 --steps 5000`，去掉 `--resume "$parent"`，其余参数保持一致。新优化器的累计计数从 0 开始，检查点是 `002500` 和 `005000`。

验证 A/B 时，75k、A 组和 B 组都先用 **执行 25 步**，并使用同一批 `2101–2130`。对照 **A 与原 75k** 看多训是否有效，对照 **B 与同一步的 A** 看换视角是否有效。选中权重后，如果第 2 节显示 40 步更好，再用该权重复核一次 25/40 步。

```powershell
foreach ($run in $runA, $runB) {
    foreach ($step in "077500", "080000") {
        $model = Join-Path $run "checkpoints/$step/pretrained_model"
        $evaluation = Join-Path $run "eval_dev_$step"
        python "Push T/scripts/evaluate.py" --checkpoint "$model" --device cuda --action-steps 25 --seeds 2101 2130 --output "$evaluation"
        if ($LASTEXITCODE -ne 0) { throw "验证失败，检查 $model" }
    }
}

# 以累计 80,000 步为例，77,500 步同样比较
Compare-PushTRuns "$dev25" (Join-Path $runA "eval_dev_080000") |
    Group-Object Before, After | Select-Object Count, Name
Compare-PushTRuns (Join-Path $runA "eval_dev_080000") (Join-Path $runB "eval_dev_080000") |
    Group-Object Before, After | Select-Object Count, Name
```

如果 B 组的平均覆盖率提高，但成功次数没有改善，先检查新增的持续接触有没有转化成达标，以及达标后保持时间是否变短。A/B 都未超过原 75k 时，保留 75k 并用轨迹定位主要失败阶段，再决定加训预算。已有的 85k 结果表明沿原设置追加步数的效果会波动。

如果轨迹仍显示接触前有规律地在边界折返，再做跨块一致性损失的独立对照。对齐同一回合中 `t` 和 `t+25` 的预测，在相同执行时刻比较两块的前后五个重叠目标，屏蔽回合末尾填充，保留 ACT 原有的动作监督和 KL 损失。测试时同时观察接触后的纠偏能力。

## 4. 锁定方案，验证 70%

用验证集锁定权重和窗口，再在 **3101–3150** 上做一次盲测。原 75k 也用这 50 局和原执行 25 步设置跑一遍，得到同种子的对照。示例中的候选权重和动作步数按实际入选结果修改。若入选的就是原 75k、执行 25 步，运行基线命令一次即可。

```powershell
$best = Join-Path $runB "checkpoints/080000/pretrained_model"
$bestExec = 25
$finalBaseline = "Push T/outputs/eval_final_75k_exec25_3101_3150"
$finalCandidate = "Push T/outputs/eval_final_candidate_3101_3150"
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 25 --seeds 3101 3150 --output "$finalBaseline"
python "Push T/scripts/evaluate.py" --checkpoint "$best" --device cuda --fps 50 --action-steps $bestExec --seeds 3101 3150 --output "$finalCandidate"
Compare-PushTRuns "$finalBaseline" "$finalCandidate" |
    Group-Object Before, After | Select-Object Count, Name
```

**35/50 是这批独立布局上的 70% 验收线。** 记录两组成功数、Wilson 95% 置信区间、失败阶段与同种子得失局。保留 checkpoint、数据路径、相机和执行窗口。历史 `3001–3050` 的 21/50 单独报告。后续若继续调参，回到开发种子，最终结果使用另一批未参与选型的布局。
