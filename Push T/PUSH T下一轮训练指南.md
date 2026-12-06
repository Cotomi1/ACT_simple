# Push-T 下一轮训练指南

当前入口是用 **522 条外部示范、307,782 帧**从头建立 ACT 基线。旧 75k、预测 100／执行 40、硬切换继续作为同场对照，最近一次独立评估在 `3201–3250` 成功 **28/50（56%）**。在阶段 1 及后续开发集选型完成前，保留该基线。[当前训练入口](PUSH%20T如何训练的.md#当前训练入口)

## 最新完成情况

| 已完成项目 | 结果 | 对下一轮的影响 |
| --- | --- | --- |
| 实验 C，旧数据 B 组权重 | RTX 5090 D v2，六组固定窗口指数 `0.01` 共 180 局。执行 20／35／40 时，预测 60 为 **4／5／5 局成功**，预测 80 均为 **0/30**。同权重、执行 35 的 5 步余弦两组均为 **15/30**。 | 此实验已结项。旧逐步集成沿用历史记录，最新一轮重跑的是六组固定窗口。 |
| 阶段 0，同一 60 步零更新权重 | 四组 120 局。硬切换 **12/30**，5 步余弦 **12/30**，指数 `0.01` **6/30**，指数加渐入渐出 **5/30**。渐变使到期目标位移 P95 **56.1 → 5.1 mm**，实际推头二阶差分 P95 **2.34 → 1.61 mm**。 | 到期跳变可压低，成功未随之增加。原指数和渐变指数各有 20 局在持续接触后仍未达到 90% 峰值覆盖。后续先比较硬切换与 5 步余弦，再验证转向和对齐所需的观测。 |

最新提交 `2ca0f94` 提供汇总、代表种子和训练机产物目录。实际逐局轨迹保存在训练机。公开提交中的 4060 零更新结果与 5090 D v2 微调结果使用不同设备和权重。它们的 60/35 指数组都曾是 5/30，成功布局完全不同，不能用相同的成功数判断微调的作用。[最新训练报告](Push-T-训练过程与结果.md)

## 仍待完成

| 顺序 | 配置 | 验收与依赖 |
| --- | --- | --- |
| **1 · 新基线** | 522 条、50 Hz、预测 100、batch 32，从头训练 **100k**，每 **10k** 保存。70k／80k／90k／100k 用执行 40 硬切换评估。 | 用 `3401–3460` 与原 75k／100/40 硬切换配对，先按成功数选阶段 1 权重。 |
| **2A · 零微调** | 从新基线初始化预测 **60／80／100**，各测执行 **10／20／35／40**，统一硬切换。 | `3401–3430` 上 **12 组 × 30 局**，先看执行 35／40。固定执行窗口比较预测长度，固定权重比较执行窗口。 |
| **2B · 等预算微调** | 三种预测长度均用新优化器、同一 522 条、batch 32 各微调 **2,500 步**。各执行窗口对照硬切换与 **5 步余弦**。每种权重留一组原版逐步集成 `0.01`。 | 先跑 35／40 的固定窗口组。完整矩阵为 **24 个固定窗口组 + 3 个逐步组**。先用 `3401–3430`，选定要保留的对照后在 `3431–3460` 复核。 |
| **2C · 单系数推理** | 用 2B 的 **60 步**权重、执行 **35**，比较 **固定窗口指数 `-1`**、原 `0.01`、硬切换。 | `3401–3430`。只新增 `-1` 一个系数，硬切换可复用 2B 的对应结果。 |
| **3 · 观测消融** | 同样的 522 条、50 Hz，固定预测时长、规划间隔和交接方式。比较原俯视+XY、加推头速度、加仿真 T 位姿与速度。 | 先实现观测和标签接口。以持续接触后的平移误差、角度误差和成功数判断。新特征先看 60k，入选后以同预算 100k 复核。 |
| **4 · 帧率消融** | 底层控制保持 50 Hz、MuJoCo 物理 500 Hz。ACT 动作帧率 **50／25 Hz**，预测都为 **2 秒**，重规划间隔都取 **0.4／0.8 秒**。 | 需要生成与训练 25 Hz 对应版本，同一批布局配对。50 Hz 的预测／执行为 100／20 或 40，25 Hz 为 50／10 或 20。 |
| **5 · 独立盲测** | 锁定候选后，用 `3501–3600` 与原 75k／100/40 硬切换同设备配对，各 **100 局**。 | 验收线 **≥70/100**，记录 Wilson 95% 区间、逐种子救回和丢失，以及配对 McNemar 结果。 |

全部闭环评估沿用 40 秒时限，覆盖率达到 90% 并保持 0.5 秒计成功。阶段 0 与旧实验 C 的结果不用于替代新 522 条模型上的对照。[阶段依据与案例](Push-T-失败复盘与实验方案.md)

## 1. 启动 522 条基线

运行[基线训练与四个检查点评估命令](PUSH%20T如何训练的.md#当前训练入口)。确认训练使用 522 条、307,782 帧、50 Hz。阶段 1 使用 LeRobot 默认训练随机种子 1000。选出 100 步权重后，把下文 `$base` 设为它的 `pretrained_model` 目录。

旧 75k 对照可用以下命令在同一 CUDA 设备上补跑。把 `$old` 改成训练机上的实际旧权重目录。

```powershell
$old = 'D:/实际路径/075000/pretrained_model'
python "Push T/scripts/evaluate.py" --checkpoint $old --device cuda --fps 50 --action-steps 40 --seeds 3401 3460 --output "Push T/outputs/stage1_old75k_3401_3460"
```

## 2A. 零微调筛选

以下命令从仓库根目录执行。本段的变量供 2B 和 2C 使用。已有匹配的 checkpoint 或逐种子结果时，运行缺项即可。阶段 1 的新 100/40 可以取其 `3401–3430` 子集作对照。

```powershell
$base = 'Push T/outputs/act_external522_b32_100k/checkpoints/实际入选步数/pretrained_model'
$root = 'Push T/outputs/stage2_external522'
$data = 'Push T/data/training/all_sources_yueduduo'
$init = @{ 60 = "$root/init_pred60"; 80 = "$root/init_pred80"; 100 = $base }
$lengths = @(60,80,100)
$windows = @(35,40,10,20)

foreach ($pred in @(60,80)) {
    python "Push T/scripts/resize_act_chunk.py" --checkpoint $base --chunk-size $pred --action-steps 40 --output $init[$pred]
}
foreach ($exec in $windows) {
    foreach ($pred in $lengths) {
        if ($pred -eq 100 -and $exec -eq 40) { continue } # 复用阶段 1 的配对结果
        python "Push T/scripts/evaluate.py" --checkpoint $init[$pred] --device cuda --fps 50 --action-steps $exec --seeds 3401 3430 --output "$root/2a_pred${pred}_exec${exec}_hard"
    }
}
```

## 2B. 各微调 2,500 步，再比较交接

三份训练均走 `--init-from`。一组的 2,500 是新优化器更新数，模型保存目录为 `checkpoints/002500/pretrained_model`。两个固定窗口方式均使用 50 Hz，同组只改变交接参数。

```powershell
$trained = @{}
foreach ($pred in $lengths) {
    $run = "$root/2b_train_pred$pred"
    python "Push T/scripts/train.py" --dataset $data --init-from $init[$pred] --output $run --steps 2500 --save-freq 2500 --batch-size 32 --device cuda
    $trained[$pred] = "$run/checkpoints/002500/pretrained_model"
}
foreach ($exec in $windows) {
    foreach ($pred in $lengths) {
        $common = @('--checkpoint', $trained[$pred], '--device', 'cuda', '--fps', '50', '--action-steps', $exec, '--seeds', '3401', '3430')
        python "Push T/scripts/evaluate.py" @common --output "$root/2b_pred${pred}_exec${exec}_hard"
        python "Push T/scripts/evaluate.py" @common --chunk-blend-steps 5 --chunk-blend-curve cosine --output "$root/2b_pred${pred}_exec${exec}_cos5"
    }
}
foreach ($pred in $lengths) {
    python "Push T/scripts/evaluate.py" --checkpoint $trained[$pred] --device cuda --fps 50 --action-steps 1 --temporal-ensemble-coeff 0.01 --seeds 3401 3430 --output "$root/2b_pred${pred}_stepwise001"
}
```

看固定执行窗口下不同预测长度的配对得失。比较硬切换与余弦时，固定同一权重、预测长度和重规划间隔。逐步组记录推理耗时 P50／P95。如果需要单独区分每步重预测与集成的影响，追加同一权重的 `--action-steps 1` 无融合参照。

## 2C. 只试固定窗口系数 -1

采用 2B 的 60 步模型和 35 步执行窗口。两块重叠时，`-1` 给新块约 73.1% 的权重，旧 `0.01` 给新块约 49.8%。观察更偏向新预测后，T 转向时纠偏是否改善。渐入渐出已在阶段 0 验证了边界平滑，这一轮只改变指数系数。

```powershell
$common = @('--checkpoint', $trained[60], '--device', 'cuda', '--fps', '50',
    '--action-steps', '35', '--seeds', '3401', '3430')
python "Push T/scripts/evaluate.py" @common --chunk-ensemble-coeff=-1 --output "$root/2c_pred60_exec35_exp_neg1"
python "Push T/scripts/evaluate.py" @common --chunk-ensemble-coeff=0.01 --output "$root/2c_pred60_exec35_exp_001"
```

硬切换复用 `2b_pred60_exec35_hard`。先看逐局成败和最终覆盖率，再对比换块与到期跳变、推头折返、稳定接触时间，以及接触后 T 块的位置和角度误差。以同批布局的成功数优先选择，最终覆盖率和失败阶段用于比较表现接近的组。

## 训练机 Codex 交付要求

1. 先找训练机已有权重、日志和逐步轨迹。用 Git 提交、数据清单、场景、权重哈希、使用的 CUDA 设备、执行参数和种子核对能否复用。保留分组目录与原始结果，补跑缺失的组或种子。
2. 阶段 1 交付训练日志、70k／80k／90k／100k 和旧 75k 的逐局结果。阶段 2 交付每组 `results.csv`、`traces/`、完整命令和配置表。迁移或新输入实验同时保存归一化统计和训练随机种子。
3. 按成功数选方案，并报告最终覆盖率、接触后失败、换块／到期跳变和实际推头折返。每个重要对照给出救回和丢失的种子。若进入观测消融，优先查看已持续接触但角度没有收敛的案例。
4. 阶段 3 和 4 的输入与数据转换先实现并验证，再做正式对照。阶段 5 的种子只在候选锁定后使用，最终回传逐局结果和分析。

