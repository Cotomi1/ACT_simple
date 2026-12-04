# Push-T ACT 训练指南

## 本轮实验

从独立测试成功 **21/50（42%）** 的 75k checkpoint 出发，先比较同一权重的动作执行窗口，再比较同一批示范换视角续训的效果。**使用现有示范，保留 LeRobot ACT。** 验收目标是在一批新布局上成功 **35/50（70%）**。`3001–3050` 已用于上轮独立测试，继续作为历史对照。[训练过程与结果](Push-T-训练过程与结果.md)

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
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 25 --seeds 2101 2130 --output "Push T/outputs/eval_75k_dev_exec25"
python "Push T/scripts/evaluate.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 40 --seeds 2101 2130 --output "Push T/outputs/eval_75k_dev_exec40"
```

每次评估写出 `results.csv` 和每局的 `traces/seed_*.csv`。按种子配对看成功次数与得失局，再看以下指标。覆盖率列为 0–1，`first_sustained_contact_s` 以连续 3 个控制步接触为准。覆盖率达到 90% 之后的保持时间仍按 0.5 秒判定。

- **接触前折返**。对比 `pre_contact_boundary_p95_mm` 与块内跳变。单局可沿 `chunk_start` 同时查看 `policy_*`、限幅后的 `command_*` 和实际 `tip_*`。跳变很大但推头实际轨迹平顺的回合，要和真实折返区分。
- **接触质量**。用 `contact_steps` 和首次持续接触时间区分完全没接触、擦碰和稳定接触。结合 `peak_coverage`、`final_coverage`、`longest_goal_hold_s` 判断推偏、推到后滑开等失效阶段。
- **窗口选择**。成功数为主，结合最终覆盖率和接触指标解释差异。两种窗口都保留换块折返时，再试在 15–40 步间选低速切换点。首轮命令只跑固定窗口对照。[PACE 动作块调度思路](https://arxiv.org/abs/2606.00537)

需要视频时，对同一局单独运行下列命令，把种子换成待检查的失败回合。

```powershell
python "Push T/scripts/infer.py" --checkpoint "$weights" --device cuda --fps 50 --action-steps 25 --seed 2101 --video "Push T/outputs/75k_seed2101_exec25.mp4"
```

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

验证 A/B 时先统一用 **执行 25 步**，把训练视角和执行窗口的影响分开。选中权重后，如果第 2 节的 40 步优于 25 步，再在同一验证集上复核两种执行窗口。

```powershell
foreach ($run in $runA, $runB) {
    foreach ($step in "077500", "080000") {
        $model = Join-Path $run "checkpoints/$step/pretrained_model"
        $evaluation = Join-Path $run "eval_dev_$step"
        python "Push T/scripts/evaluate.py" --checkpoint "$model" --device cuda --action-steps 25 --seeds 2101 2130 --output "$evaluation"
        if ($LASTEXITCODE -ne 0) { throw "验证失败，检查 $model" }
    }
}
```

如果换视角后接触质量改善，轨迹还显示接触前有规律地在边界折返，再做跨块一致性损失的独立对照。对齐同一回合中 `t` 和 `t+25` 的预测，在相同执行时刻比较两块的前后五个重叠目标，屏蔽回合末尾填充，保留 ACT 原有的动作监督和 KL 损失。该损失待上述指标支持后再实现。

## 4. 锁定方案，验证 70%

用验证集锁定权重和窗口，盲测一次 **3101–3150**。示例中的权重和动作步数按实际入选结果修改。

```powershell
$best = Join-Path $runB "checkpoints/080000/pretrained_model"
$bestExec = 25
python "Push T/scripts/evaluate.py" --checkpoint "$best" --device cuda --fps 50 --action-steps $bestExec --seeds 3101 3150 --output "Push T/outputs/eval_final_3101_3150"
```

**35/50 是这批独立布局上的 70% 验收线。** 记录 checkpoint、数据路径、相机、执行窗口、成功数、Wilson 95% 置信区间，以及接触和覆盖率数据。比较可用的历史结果时，保留 75k 的 21/50 和历史种子范围，报告每组实测结果。
