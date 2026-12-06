# Panda Push-T 纯单一策略人类示范（546 条）数据集、60k 最优权重与调优工作区

本目录（`Push T/human_only_546/`）包含基于 **701 条纯人工单人自采轨迹**经 **50 Hz `float32` 动作严格物理复放清洗**得到的 **546 条（279,134 帧）纯单一策略人类数据集**、首轮即突破 **80.0% 开发集 / 76.0% 独立盲测**的 **60k 模型检查点（含优化器状态）**，以及全套免改路径的快速加载训练、宽窗口评估与逐帧 `traces/` 物理诊断脚本。

---

## 一、目录结构（直接位于 `Push T/human_only_546/` 下，无需解压）

```text
Push T/human_only_546/
├── README.md
├── checkpoints/
│   └── round1_c60_kl10_60k/
│       └── checkpoints/
│           └── 060000/
│               ├── pretrained_model/   # 推理与 --init-from 微调权重 (~197 MB, SHA256前12位: fb0697391683)
│               └── training_state/     # AdamW 优化器与 RNG 状态 (~393 MB, 供 --resume 无缝续训)
├── data/
│   ├── human_only_verified_v2/         # 546 回合 / 279,134 帧 LeRobot v2.1 训练集 (50 Hz, 96x96 overhead RGB)
│   └── human_only_verified_hdf5/       # 546 条原始复放合格 MuJoCo HDF5 (供重渲染其他视角或读取仿真真值)
├── scripts/
│   ├── train_human.py                  # 高速内存加载训练器 (--fast-data, 支持全开放超参与中途停顿过滤)
│   ├── eval_and_report.py              # 单次评估 + Wilson 95% 置信区间 + 自动更新日志/图表
│   ├── batch_eval_round.py             # 多检查点两阶段筛选 + 宽谱 action_steps 扫描 + 自动轨迹诊断
│   └── deep_trace_diagnose.py          # 逐局 traces/seed_*.csv 几何与动力学失败机制深挖工具
└── reports/
    ├── experiment_log.md               # 当前完整实验日志与跨基线对照表
    ├── summary_table.csv               # 机器可读全量评估汇总 CSV
    ├── cleaning_report_all701.csv      # 701 条原始自采逐条 50 Hz 复放清洗明细
    ├── dataset_v2_audit.json           # 546 条数据集长度、起手/中途停顿帧与末尾驻留统计
    ├── trace_diagnostics/              # 开发集与盲测失败局逐种子物理诊断报告 (.md / .json)
    └── figures/                        # 自动生成的高清对比图表 (.png)
```

---

## 二、当前模型核心指标与校验信息

- **模型检查点路径**：`Push T/human_only_546/checkpoints/round1_c60_kl10_60k/checkpoints/060000/pretrained_model`
- **`model.safetensors` SHA256**：`fb0697391683d0aaa267a187bfdca3d6c99c532c2994a18b9eb38823b1d00483`
- **模型训练超参**：在纯人类数据集 `human_only_verified_v2`（546 条 / 279,134 帧）上从零训练 `60,000` 步，`batch_size=32`，`chunk_size=60`，`n_action_steps=35`，`vision_backbone=resnet18`，`lr=1e-5`，`kl_weight=10.0`，`dropout=0.1`。
- **人类示范核心特征**：**纯单人、单一策略**——严格遵循**“先在目标区外旋转对齐 T 块角度，再沿直线平行推入目标并稳态保持 0.5 秒”**，消除了多来源规划器混合数据中的多模态策略冲突与硬编码停顿（全集起手停顿仅 `0.38%`，`≥0.5 s` 中途长停顿仅 `1.12%`）。

### 同口径闭环评估成绩对比（50 Hz、40 秒超时、90% 覆盖率保持 0.5 秒）

| 模型 / 数据集方案 | 开发集 `2201–2230` (30 局) | 独立盲测 (50 局未见种子) | 平均最终覆盖率 (盲测) |
| :--- | :--- | :--- | :--- |
| 队友原 75k 基线（528 混合规划器集，`exec40_hard`） | 14/30 (46.7%) *[4060]* | 28/50 (56.0%) *[`3201–3250`]* | 67.1% |
| 混合数据集 593 条（528 + 65 人类，`exec40_hard`） | 19/30 (63.3%) | 32/50 (64.0%) *[`3301–3350`]* | 76.5% |
| 混合数据集 660 条（528 + 132 人类，`exec35_hard`） | 19/30 (63.3%) | 28/50 (56.0%) *[`3401–3450`]* | 73.2% |
| 队友 528 集继续训练最新进展（`action_steps=40`） | — | 68.0% | — |
| **本分支纯人类 546 条 `060000`（`exec40_hard` 硬切换）** | **21/30 (70.0%)** | — | — |
| **本分支纯人类 546 条 `060000`（`exec40_cosine5` 余弦融合）** | **24/30 (80.0%)** | **38/50 (76.0%)** *[`3501–3550`]* | **82.0%**（峰值 **83.3%**） |

---

## 三、队友拉取与快速上手命令（PowerShell 示例）

### 0. 拉取本分支（含 Git LFS 大文件）

```powershell
git fetch origin
git checkout pusht-human546
git lfs pull
# 若网络拉取 LFS 较慢，也可直接运行仓库自带加速脚本：
python "Push T/scripts/download_shared.py" --all
```

### 1. 直接复现当前最优模型评估（重点注意推理参数！）
> **关键提示**：`config.json` 中默认记录的 `n_action_steps` 为 `35`，而实测最优推理配置为 **`--action-steps 40 --chunk-blend-steps 5 --chunk-blend-curve cosine`**（单次执行 40 步 + 换块前 5 步余弦平滑融合）。评估时请务必带上这三个参数！

在仓库根目录 `ACT_simple` 下运行：

```powershell
conda activate act-pusht
$ckpt = "Push T/human_only_546/checkpoints/round1_c60_kl10_60k/checkpoints/060000/pretrained_model"

# 复现开发集 2201-2230 (24/30 = 80.0%)
python "Push T/scripts/evaluate.py" --checkpoint $ckpt --device cuda --fps 50 --seeds 2201 2230 --action-steps 40 --chunk-blend-steps 5 --chunk-blend-curve cosine --output "Push T/outputs/repro_human546_dev"

# 复现独立盲测 3501-3550 (38/50 = 76.0%)
python "Push T/scripts/evaluate.py" --checkpoint $ckpt --device cuda --fps 50 --seeds 3501 3550 --action-steps 40 --chunk-blend-steps 5 --chunk-blend-curve cosine --output "Push T/outputs/repro_human546_blind3501"
```

### 2. 继续训练 / 微调 / 从头开放调参
进入 `Push T/human_only_546` 目录即可直接运行（脚本自动向上两级定位 `ACT_simple`，无需手动改路径；注意将 `--output` 指向仓库外部目录如 `../ACT_runs/...` 以保持 `git status` 干净）：

```powershell
cd "Push T/human_only_546"

# (可选) 10秒逐张量校验 FastHumanPushTDataset 与官方 LeRobotDataset 完全一致
python scripts/train_human.py --dataset data/human_only_verified_v2 --output D:/pusht_runs/_check --verify-fast-data

# 方式 A：基于 060000 无缝恢复优化器状态续训至 80k / 100k 步 (--resume 传到 060000 目录)
python scripts/train_human.py `
  --resume checkpoints/round1_c60_kl10_60k/checkpoints/060000 `
  --dataset data/human_only_verified_v2 `
  --output D:/pusht_runs/round2_resume_c60_to80k `
  --steps 80000 --save-freq 5000 --batch-size 32 --device cuda --fast-data

# 方式 B：基于 060000 权重更换低学习率与低 kl_weight 精调 15k 步 (--init-from 传到 pretrained_model 目录)
python scripts/train_human.py `
  --init-from checkpoints/round1_c60_kl10_60k/checkpoints/060000/pretrained_model `
  --dataset data/human_only_verified_v2 `
  --output D:/pusht_runs/ft_c60_lr3e6_kl2_15k `
  --steps 15000 --save-freq 2500 --batch-size 32 --lr 3e-6 --kl-weight 2.0 --dropout 0.05 --device cuda --fast-data

# 方式 C：从零开放探索更大预测视野 (如 chunk_size=90/100, kl_weight=2.0, 可选过滤中途 >=10 帧微停顿)
python scripts/train_human.py `
  --dataset data/human_only_verified_v2 `
  --output D:/pusht_runs/fresh_c90_kl2_nopause_70k `
  --steps 70000 --save-freq 5000 --batch-size 32 `
  --chunk-size 90 --action-steps 45 --lr 1e-5 --kl-weight 2.0 --drop-mid-pause-ge 10 `
  --vision-backbone resnet18 --seed 1002 --device cuda --fast-data
```

### 3. 一键批量筛选检查点 + 宽谱窗口扫描 + `traces/` 深度物理诊断
```powershell
python scripts/batch_eval_round.py `
  --run-dir D:/pusht_runs/round2_resume_c60_to80k `
  --round-name round2_resume_c60_to80k `
  --min-step 65000 --primary-exec 40 --wide-sweep
```

---

## 四、后续调优指南（基于首轮 `traces/` 逐帧深挖的实证建议）

1. **已验证的动作窗口规律（不要再用短窗口 `<25` 步，也不要用 `--chunk-ensemble-coeff 0.01`）**
   - 在 `060000` 上实测：`exec15_hard = 6.7%`、`exec20_hard = 33.3%`、`exec25_hard = 66.7%`、`exec35_hard = 66.7%`、`exec40_hard = 70.0%`、`exec50_hard = 70.0%`、**`exec40_cosine5 = 80.0%`**。
   - 执行窗口在 **`40–50` 步配合 `5` 步余弦融合（`cosine5`）** 最能兼顾人类连续长轨迹连贯性与换块平滑度。

2. **头号提分突破口：解决“85%–89.7% 临界区提前原地驻留”（占剩余失败局的 ~55%！）**
   - 开发集失败局 `2202 (85.1%)`、`2206 (89.5%)`、`2220 (85.7%)` 及盲测 `3501 (89.7%)`、`3529 (90.0% 未满 0.5s)` 中，策略已将 T 块旋转角度对齐到 **`0.3°–0.9°` 误差内**，但在距目标中心还差 **`5–7 mm`**（`96×96` 图像中仅约 **1 个像素**）时提前进入末尾保持静止。
   - **优先推荐尝试**：① **延长训练步数至 `75k–90k`**；② **降低 `kl_weight` 至 `1.0 ~ 3.0`**（单人单模态策略无需高 KL 正则，降低后可显著收紧 1 像素级位置残差）；③ 启用 `--drop-mid-pause-ge 10` 或尝试 `--vision-backbone resnet34`。

3. **二号突破口：更大 `chunk_size = 80 ~ 100` 改善工作区侧边界（`|y| → 0.25m`）外圈大角度对齐**
   - 少数初始大角度差（`|Δyaw| > 90°`）且靠近 `y = ±0.15m` 的布局在外圈调角时因中途换块推块越界；同一模型拉长到 `exec50` 即可救回，因此训练 `chunk_size = 80 / 100`（配 `exec40_cosine5` 或 `exec50_cosine5`）非常值得在 5090 上验证。

4. **严格盲测种子隔离提醒（防止测试集污染）**
   - 开发集选型请始终固定使用 **`2201–2230`**（30 局）；
   - 历史已消耗盲测种子段：`3001–3050`、`3101–3150`、`3201–3250`、`3301–3350`、`3401–3450` 以及本次首轮纯人类盲测已用的 **`3501–3550`**；
   - **后续在开发集选出超越 `24/30 (80.0%)` 的新模型后，请从全新的 `3601–3650`（再下一轮 `3701–3750`）起用独立盲测！**
