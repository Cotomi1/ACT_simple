# PUSH T 如何训练

本指南按训练记录里的 **Windows、RTX 5090 D v2、Python 3.10、MuJoCo 3.14.0、LeRobot 0.3.3、PyTorch 2.7.1+cu128** 编写。命令从仓库根目录运行。

## 最新结果与下一轮目标

**主架构继续用 ACT。** 下一轮沿用当前的 RGB＋推杆 XY 输入、绝对 XY 输出以及 50 Hz 控制，先修接触前来回退让和接触后的恢复。优先用已训练的权重做小规模闭环对照，再按结果决定是否扩大训练。

| 阶段 | 已核对的结果 | 对下一轮的意义 |
| --- | --- | --- |
| 接口短训 | 3 条、1k 步、预测／执行 20／5，仅测 `seed 42`，峰值覆盖率 0% | 验证训练和推理入口。 |
| v2 ManiSkill 10k | 269 条、142,342 帧，batch 8，名义采样量 0.56 遍。10 个种子 0/10，平均峰值 20.8%、最终 4.4%。`1004`、`1008` 一度达到 81.2% 和 85.3%，随后失去对齐 | 需要分别看能否接触、能否纠偏，以及能否保持在目标处。 |
| v3 多来源 10k、20k | 529 条。两轮均为 0/10，20k 的平均最终覆盖率升至 26.4% | 同一更新步数下加入更多帧，会改变每个样本的平均访问次数。训练长度和数据来源的效果需要对照。 |
| v3 多来源 40k、60k | 成功从 3/10 升至 4/10，中间 45k、50k、55k 均为 2/10 | 保留中间权重，用相同闭环布局挑 checkpoint。 |

| 检查点 | 旧回归集成功数 | 平均峰值覆盖率 | 平均最终覆盖率 | 训练损失 |
| --- | ---: | ---: | ---: | ---: |
| 60k | 4/10 | 56.0% | **54.0%** | 0.156 |
| 70k | **5/10** | 46.8% | 46.6% | 0.137 |
| 90k | 3/10 | **57.0%** | 49.7% | 0.114 |
| 100k | 4/10 | 45.3% | 45.2% | **0.110** |

最近一轮从 60k 续训到**累计 100k**，这一段使用 **batch size 32**。70k 在旧回归集中成功次数最多，60k 的平均最终覆盖率最高，100k 是最新权重。先在同一设备、同一推理设置下用新布局比较 60k、70k、100k。模型选择看仿真成功率，成功次数相同时参考平均最终覆盖率。[最新训练记录](Push-T-训练过程与结果.md)

### 接触前反复抖动

100k 的 `seed 1008` 在 CPU 回放时，块内相邻目标点位移 P95 为 **2.5 mm**，换块时为 **28.5 mm**。约 3.0、3.5、4.0 秒，推杆距块体约 5–7 mm 时收到反向目标并退开。整个 40 秒只出现一个接触控制步，峰值覆盖率 4.1%。在这个案例里，换块给出的新目标会让推杆在接触前改道。控制器会把实际下发的目标限制在约 **5 mm/步**，因此应同时观察策略目标、控制器命令和推杆的位置。[失败视频](media/act_100k_failure_seed1008.mp4) · [控制器配置](Panda-MuJoCo-PushT/configs/collect.yaml)

逐条扫描筛选版全部 **526 条**，训练标签在相邻帧之间的位移 P95 为 **4.64 mm**，最大约 **5.00 mm**。失败案例的 28.5 mm 是换块处的策略原始目标跳变，明显超过示范中的单步动作尺度。同一数据中有 481 条由同一个 MuJoCo 规划器生成，占约 96.7% 的帧。优先验证跨块目标和接触前示范覆盖，保留不同来源提供的起点多样性。

相同 CPU 复测中，5 步过渡让 100k 的平均边界目标跳变从 **25.13 降至 4.66 mm**，成功从 **2/10 到 4/10**，但 `1008` 仍超时且接触数降为零。70k 的跳变也从 **25.05 降至 4.27 mm**，成功却从 **5/10 降至 2/10**。因此，70k 默认用硬切换，100k 的 5 步过渡只作为同权重对照。历史表中的 100k 4/10 和这次 CPU 硬切换的 2/10 来自两次评估，各自比较同一设备和口径下的结果。[推理对照记录](Push-T-训练过程与结果.md#动作块切换抖动与推理对照)

### 论文和公开实现

| 参考 | 在本项目中怎么用 |
| --- | --- |
| **Zhao 等，ACT（RSS 2023）**。官方 `temporal_agg` 在每步重新预测，把不同动作块对同一时刻的预测加权平均。LeRobot 0.3.3 自带的时间集成要求 `n_action_steps=1`。[论文](https://arxiv.org/abs/2304.13705) · [ACT 官方代码](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py#L248) · [LeRobot 配置](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/act/configuration_act.py#L148) | 借用按绝对时间对齐的原则，仅在换块时混合少数步。原 40k 的逐步预测加集成、每 5 或 10 步重新预测都曾是 0/10，本轮固定执行 25 步。 |
| **Black 等，Real-Time Chunking（2025）**。通过在下一块生成时约束与上一块衔接的部分，提高动作接续一致性。公开实现针对流式动作策略。[论文](https://arxiv.org/abs/2506.07339) · [作者代码](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) | 当前 ACT 先做轻量的同时间步过渡。若纠偏训练后边界仍明显，再考虑两次预测之间的重叠一致性损失。 |
| **Ross 等，DAgger（AISTATS 2011）**。在当前策略实际到达的状态上收集专家标签。[论文及算法](https://proceedings.mlr.press/v15/ross11a.html) | 对接触前来回退让的状态，用现有 MuJoCo 规划器生成能继续接近、接触并完成任务的示范。 |
| **Chi 等，Diffusion Policy（RSS 2023）**。公开 Push-T 的视觉配置使用两步观测，滚动执行动作块。[论文](https://arxiv.org/abs/2303.04137) · [公开配置](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml#L12) | 若相近单帧经常对应相反的接近方向，再试观测历史，判断推杆正在靠近还是退开。LeRobot 0.3.3 的 ACT 只接收单步观测，这需要改模型和重新训练。 |

## 1. 准备环境和数据

已有环境时激活 `act-pusht`。新环境用以下命令安装。`nvidia-smi` 显示实际 GPU 和显存，最后一条会执行 CUDA 运算。

```powershell
conda create -n act-pusht python=3.10 pip -y
conda activate act-pusht
python -m pip install -r "Push T/requirements.txt"
python -m pip check
nvidia-smi
python -c "import mujoco, torch; print('MuJoCo', mujoco.__version__, 'PyTorch', torch.__version__, 'CUDA wheel', torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print('CUDA tensor test', torch.ones(8, device='cuda').sum().item())"
```

应看到 MuJoCo 3.14.0、PyTorch 2.7.1+cu128、CUDA 构建版本 12.8、计算能力 `(12, 0)` 和 `CUDA tensor test 8.0`。

需要新克隆时，按下面步骤获取 529 条发布版和评估所需的场景样例。已有克隆可从仓库根目录运行最后一行。Git LFS 传输不稳定时，可以在同一提交上运行 `python "Push T/scripts/download_shared.py"`。

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Cotomi1/ACT_simple.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location ACT_simple
git lfs pull --include="Push T/data/training/all_sources_yueduduo/**,Push T/Panda-MuJoCo-PushT/examples/**" --exclude=""
```

| 数据版本 | 示范 / 帧 | 用途 |
| --- | ---: | --- |
| GitHub 发布版 `all_sources_yueduduo` | 529 / 312,949 | 复现 60k 及之前的扩展集 |
| 训练记录的 `all_sources_yueduduo_clean` | 528 / 312,242 | 复现 70k–100k，剔除了 707 帧的自采示范 |
| 本机筛选版 | 526 / 310,533 | 下一轮基线，已删除 529 条版的原编号 3、4、5 |

把本机筛选版的 `data/` 和 `meta/` 一起复制到训练机的一个新目录，以下用 `all_sources_yueduduo_filtered` 为例。复现旧实验时，将变量改成对应版本的路径。记录每次训练的数据路径、回合数、帧数和 Git 提交。

```powershell
$trainData = 'Push T/data/training/all_sources_yueduduo_filtered'
python -c "import json, sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/'meta/info.json').read_text()); files=list((p/'data').rglob('*.parquet')); print(m['codebase_version'],m['fps'],m['total_episodes'],m['total_frames']); assert m['codebase_version']=='v2.1' and m['fps']==50; assert len(files)==m['total_episodes']; assert all(f.open('rb').read(4)==b'PAR1' for f in files), 'Missing Git LFS payload'" $trainData
```

**先复核 707 帧的争议示范。** 训练记录中，自采 `episode_000006.hdf5` 的峰值为 **89.53%**。本机用 GitHub 发布版第 **8** 条的 `float32` 动作和对应 HDF5 复放，得到 **92.54%** 并达标。其动作与本机筛选版第 **5** 条逐点一致。两边先核对 HDF5 哈希、来源路径、动作序列、MuJoCo 版本和回放入口。若训练机用同一输入仍不能达标，从两组共同使用的基线中剔除这条并重新导出。以 526 条版为起点，此时应得到 **525 条、309,826 帧**。保留原件供复核。

```powershell
$raw = 'Push T/data/self_collected/published/episode_000006.hdf5'
git lfs pull --include="$raw" --exclude=""
Get-FileHash -LiteralPath $raw -Algorithm SHA256
python "Push T/scripts/infer.py" --replay-actions --episode $raw --fps 50
python "Push T/scripts/infer.py" --replay-actions
```

发布版该 HDF5 的 SHA-256 为 `7c09224159610354be4e186d7e84a96911107ef3b6d2c9d8e3cf97c34d28e4bc`。最后一个命令使用仓库随场景提供的公开样例，应输出 `Success: True`。

## 2. 用新布局选续训起点

| 种子 | 用途 |
| --- | --- |
| `1001–1010` | 旧回归集，检查是否退步 |
| `2001–2020` | 新验证集，比较候选和后续实验 |
| `3001–3050` | 最终测试集，选定方案后评估 |
| `4001–4200` | 采集纠偏示范的新布局种子 |

将下面的函数复制到 PowerShell。它调用仓库当前的 `infer.py`，每个种子最多执行 2,000 步，成功时提前结束。CSV 中的覆盖率是百分数。

```powershell
function Measure-PushT {
    param([string]$Checkpoint, [int[]]$Seeds, [string]$Csv, [string]$Device = 'cuda', [int]$BlendSteps = 0)

    if (!(Test-Path -LiteralPath (Join-Path $Checkpoint 'model.safetensors'))) {
        throw "Checkpoint weights are missing: $Checkpoint"
    }
    if (Test-Path -LiteralPath $Csv) { throw "Choose a new CSV path: $Csv" }

    $rows = foreach ($seed in $Seeds) {
        $line = python "Push T/scripts/infer.py" --checkpoint $Checkpoint --device $Device --fps 50 --steps 2000 --seed $seed --chunk-blend-steps $BlendSteps |
            Select-Object -Last 1
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for seed $seed" }
        $match = [regex]::Match([string]$line, '^50 Hz \| Success: (True|False) \| peak coverage: ([0-9.]+)% \| final coverage: ([0-9.]+)%$')
        if (!$match.Success) { throw "Unexpected output for seed $seed ($line)" }
        [pscustomobject]@{
            seed = $seed
            success = $match.Groups[1].Value -eq 'True'
            peak_pct = [double]::Parse($match.Groups[2].Value, [cultureinfo]::InvariantCulture)
            final_pct = [double]::Parse($match.Groups[3].Value, [cultureinfo]::InvariantCulture)
        }
    }
    $rows | Export-Csv -LiteralPath $Csv -NoTypeInformation -Encoding utf8
    $n = @($rows).Count
    $wins = @($rows | Where-Object { $_.success }).Count
    $p = $wins / $n
    $z = 1.96
    $denom = 1 + $z*$z/$n
    $center = ($p + $z*$z/(2*$n)) / $denom
    $half = $z * [math]::Sqrt(($p*(1-$p) + $z*$z/(4*$n))/$n) / $denom
    $meanPeak = ($rows | Measure-Object -Property peak_pct -Average).Average
    $meanFinal = ($rows | Measure-Object -Property final_pct -Average).Average
    '{0}/{1} ({2:P1}), mean peak {3:F1}%, mean final {4:F1}%, Wilson 95% [{5:P1}, {6:P1}]' -f $wins,$n,$p,$meanPeak,$meanFinal,($center-$half),($center+$half)
}
```

在保存权重的训练机上先比较 60k、70k 和 100k，三组都使用默认的硬切换。`--checkpoint` 接收 `pretrained_model` 目录。优先选新验证集成功数较高的候选，成功次数相同再比较平均最终覆盖率。选定后用 `1001–1010` 检查旧回归集表现。

```powershell
$run60 = 'Push T/outputs/act_pusht_v3_60k_control'
$runV3Clean = 'Push T/outputs/act_pusht_v3_100k_b32_clean'
$valSeeds = 2001..2020
Measure-PushT (Join-Path $run60 'checkpoints/060000/pretrained_model') $valSeeds 'Push T/outputs/val_60k_2001_2020.csv'
Measure-PushT (Join-Path $runV3Clean 'checkpoints/070000/pretrained_model') $valSeeds 'Push T/outputs/val_70k_2001_2020.csv'
Measure-PushT (Join-Path $runV3Clean 'checkpoints/100000/pretrained_model') $valSeeds 'Push T/outputs/val_100k_2001_2020.csv'
```

### 同权重诊断接触前抖动

仓库版 `infer.py` 现在支持 `--chunk-blend-steps` 和 `--trace`。默认 `0` 保留原来的 ACT 动作队列。以 `5` 为例，换块后的第 0–4 步，用旧块的第 25–29 项和新块的第 0–4 项混合，新块权重依次为 1/6 到 5/6。两块预测的是各步同一个执行时刻，之后直接执行新块。每 25 步取新观测的频率保持一致。训练机原有实验版的权重细节，以它自己的代码为准。

先复现 100k 的 `1008`，再抽查报告中受益的 `1004`。同一权重、种子和设备分别执行 `0` 和 `5`，查看两个 trace。当 CUDA 用于正式评估时，两种设置也都用 CUDA。

```powershell
$ckpt100 = Join-Path $runV3Clean 'checkpoints/100000/pretrained_model'
foreach ($blend in 0, 5) {
    $trace = 'Push T/outputs/act100k_seed1008_blend{0}.csv' -f $blend
    python "Push T/scripts/infer.py" --checkpoint $ckpt100 --device cpu --fps 50 --steps 2000 --seed 1008 --chunk-blend-steps $blend --trace $trace
    if ($LASTEXITCODE -ne 0) { throw "Trace failed for blend $blend" }
}
```

每行记录一个控制步。`chunk_start` 标记换块，`policy_*` 是策略原目标，`setpoint_*` 是过渡后的目标，`command_*` 是控制器限幅后的目标，`tip_*` 是实际末端位置。`stick_t_contact=1` 表示该控制步结束时推杆与 T 块存在有效接触。比较**首次接触、首次连续接触 3 步、接触控制步数、首触前实际推杆二阶差分 P95 和成功率**。连续 3 步是用于区分擦碰的诊断指标，任务成功依旧按覆盖率和保持时间判定。全程未接触的回合也要计入统计。若过渡压低了跳变但仍迟迟无法接触，下一轮优先补接近与恢复示范。

```powershell
$approachMetrics = @'
import csv
import sys
import numpy as np

for path in sys.argv[1:]:
    with open(path, encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    contacts = [i for i, row in enumerate(rows) if row['stick_t_contact'] == '1']
    stable = next((i for i, k in zip(contacts, contacts[2:]) if k == i + 2), None)
    stop = contacts[0] if contacts else len(rows)
    tip = np.array([[float(r['tip_x_m']), float(r['tip_y_m'])] for r in rows[:stop]])
    p95 = np.percentile(np.linalg.norm(np.diff(tip, n=2, axis=0), axis=1), 95) * 1000 if stop >= 3 else None
    print(path, 'first_contact_s=', rows[stop]['time_s'] if contacts else 'none',
          'first_sustained_contact_s=', rows[stable]['time_s'] if stable is not None else 'none',
          'contact_steps=', len(contacts), 'pre_contact_tip_d2_p95_mm=', p95)
'@
$approachMetrics | python - 'Push T/outputs/act100k_seed1008_blend0.csv' 'Push T/outputs/act100k_seed1008_blend5.csv'
```

## 3. 增加纠偏示范并做等预算对照

### 采集和验收

先采 **30–60 条**，其中约一半来自**尚未接触但已出现换块退让**的状态。其余覆盖推偏后换侧、失去接触后重新绕行，以及终点的平移或角度微调。用 `4001–4200` 运行选中的 ACT 权重，在第一次退让前或错误转向时保存 **MuJoCo 积分状态、上一条限幅后实际下发的 XY 命令、采集种子和失败帧编号**。同一失败回合优先留一个有代表性的起点，减轻重复取样。

现有 `repair_demos.py` 从起始布局重置。要生成失败状态上的纠偏示范，需要新增从上述状态恢复并调用 `PushPlanner.choose` 的入口。接近阶段由规划器绕到可推动的接触边，继续推到成功。规划器可以读取仿真中的 T 块真值生成专家动作，ACT 的输入仍是俯视 RGB 和推杆实测 XY。保存从失败帧恢复到成功的 HDF5，并用相同起始状态复放 **50 Hz float32** 动作。验收要求 **覆盖率至少 90%，持续 0.5 秒**。`--trace` 提供定位帧号用的诊断 CSV，采集入口还需保存完整的仿真状态。[本地再规划代码](scripts/repair_demos.py) · [动作复放验收](scripts/retarget.py)

生成入口完成后，把通过复放的 `episode_*.hdf5` 放到 `Push T/data/recovery_raw/`，用现有导出脚本追加到已复核的基线。导出后检查来源清单和帧数，再抽读新回合的 RGB、状态和二维动作。

```powershell
$recoveryData = 'Push T/data/training/all_sources_yueduduo_recovery'
python "Push T/scripts/data.py" --base-dataset $trainData --raw-dir 'Push T/data/recovery_raw' --output $recoveryData --fps 50
```

### 从已有 checkpoint 继续训练

A 组用共同基线，B 组在同一基线上加入纠偏示范。两组从**同一个模型和优化器 checkpoint**恢复，沿用训练机最近一轮已跑通的 **batch size 32**，各追加 **20,000 步**，每 **5,000 步**保存一次。两组保持动作块参数和其它设置一致。每组约采样 **64 万个训练起始帧**，相当于 526 条基线的约 **2.1 遍**。如果还要区分纠偏内容与数据增量的效果，可加一组等帧数的普通再规划示范。

公开版 `train.py` 支持 `--resume` 和 `--save-freq`。`--resume` 指向类似 `checkpoints/100000/` 的目录，里面需要同时有 `pretrained_model/` 和 `training_state/`。这会恢复 ACT 权重和归一化缓冲区，以及原优化器、随机状态和累计步数。每组使用新输出目录。训练机的实验版若仍使用 `--fast-data`，两组用相同脚本和同样的取数设置。

```powershell
$parentStep = 100000  # 根据验证结果可选 70000 或 60000
$parentRun = if ($parentStep -eq 60000) { $run60 } else { $runV3Clean }
$parent = Join-Path $parentRun ('checkpoints/{0:D6}' -f $parentStep)
$finalStep = $parentStep + 20000
$runA = 'Push T/outputs/act_ab_{0}_base_b32' -f $parentStep
$runB = 'Push T/outputs/act_ab_{0}_recovery_b32' -f $parentStep

python "Push T/scripts/train.py" --resume $parent --dataset $trainData --output $runA --steps $finalStep --save-freq 5000 --device cuda --batch-size 32
python "Push T/scripts/train.py" --resume $parent --dataset $recoveryData --output $runB --steps $finalStep --save-freq 5000 --device cuda --batch-size 32
```

`--steps` 是**累计步数**。100k 追加 20k 时填 `120000`，若新验证集选中 70k 或 60k，则分别填 `90000` 或 `80000`。确认日志中的起始步数、累计目标、数据路径和帧数，以及 `50 Hz`、预测 `100`、执行 `25` 的动作配置。旧权重若缺少 `pusht.json`，核对原实验的频率后显式传 `--checkpoint-fps 50`。

先用 `--chunk-blend-steps 0` 在 `2001–2020` 对比两组等步数的 checkpoint。每追加 5,000 步评估一次，记录成功数、无接触数、首个稳定接触的时间和最终覆盖率。如果纠偏组更容易接触且闭环成功数改善，再用同一权重单独比较过渡 `0` 和 `5`。若两组到计划终点仍大部分回合无法接触，先抽查新示范是否真正覆盖了近块退让的状态，再决定是否加训。

**只有 `pretrained_model/` 时**，可以通过 `--init-from` 保留已学到的 ACT 权重，以新优化器开始一个 20,000 步微调分支。该分支的计数从 0 开始。在 A/B 中使用同一加载方式，两组都从这个 `pretrained_model/` 起步。

```powershell
$weights = Join-Path $parent 'pretrained_model'
python "Push T/scripts/train.py" --init-from $weights --dataset $trainData --output "Push T/outputs/act_warm_base_b32" --steps 20000 --save-freq 5000 --device cuda --batch-size 32
python "Push T/scripts/train.py" --init-from $weights --dataset $recoveryData --output "Push T/outputs/act_warm_recovery_b32" --steps 20000 --save-freq 5000 --device cuda --batch-size 32
```

### 公开仓库的从头训练入口

从头训练时先做 200 步 GPU 短训，检查显存、有限损失和 checkpoint 保存。若使用公开版从头跑独立对照，两组统一用 **batch size 32、100,000 步**，以 526 条版估算约 10.3 遍的数据量。正式训练使用预训练 ResNet-18，需要联网或已有缓存。

```powershell
python "Push T/scripts/train.py" --dataset $trainData --output "Push T/outputs/act_5090dv2_smoke_b32" --device cuda --steps 200 --batch-size 32 --chunk-size 100 --action-steps 25 --no-pretrained-backbone

python "Push T/scripts/train.py" --dataset $trainData --output "Push T/outputs/act_5090dv2_base_b32_s100k" --device cuda --steps 100000 --batch-size 32 --chunk-size 100 --action-steps 25
```

短训权重应出现在 `checkpoints/000200/pretrained_model/`。正式版默认每 20,000 步和最后一步保存。B 组沿用正式命令，替换 `--dataset` 和 `--output`。从头训练和续训分别对照。

## 4. 推理对照和最终验收

**可选的训练改进。** 如果纠偏示范让模型更容易接触，但换块跳变仍然明显，单开一组训练，保留 ACT 原来的动作 L1 和 KL 损失，再试重叠一致性项。从同一回合取 `t` 和 `t+25` 的两次观测，对齐分别从第 25 项和第 0 项开始的 5 个预测目标，只对真实存在于同一回合的标签算差异。使用与推理一致的确定性预测，并对旧块一侧停止梯度。先做系数 `0` 与小权重的对照，按相同闭环指标决定是否保留。这一项需要新增配对采样和损失代码。

**最终测试。** 在验证集上锁定 checkpoint 和推理设置后，用 `3001–3050` 做一次独立评估。把 `$best` 改成最终选中权重的 `pretrained_model` 目录。

```powershell
$best = 'Push T/outputs/act_pusht_v3_100k_b32_clean/checkpoints/070000/pretrained_model'
$bestBlend = 0  # 使用验证集选定的过渡配置
Measure-PushT $best (3001..3050) 'Push T/outputs/final_test_3001_3050.csv' -BlendSteps $bestBlend
```

报告成功数、成功率、Wilson 95% 置信区间、平均峰值及平均最终覆盖率。**40/50 达到这批独立测试布局上的 80% 目标**。检查单个失败回合时，可以加 `--video` 保存视频。所有组沿用 40 秒时限和 0.5 秒保持标准。
