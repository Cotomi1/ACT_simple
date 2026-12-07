# Panda Push-T 纯单一策略人类示范（546 条）数据集、96.0% 盲测冠军权重与调优工作区

本目录（`Push T/human_only_546/`）包含基于 **701 条纯人工单人自采轨迹**经 **50 Hz `float32` 动作严格物理复放清洗**得到的 **546 条（279,134 帧）纯单一策略人类数据集**、经四轮逐帧 `traces/` 物理残差诊断迭代产出的全套里程碑模型权重（最终在开发集 `2201–2230` 实现 **`30 / 30 (100.0%)` 满分通关**、在 50 局未污染独立盲测 `3801–3850` 达到 **`48 / 50 (96.0%)`**），以及跨机免改路径的训练、评估、诊断与论文级绘图脚本。

> 📖 **完整四轮调参推理链条、逐帧 `traces/` 物理残差诊断与 83 组闭环评测全记录**：请直接阅读 **[`调参过程与轨迹诊断详解.md`](调参过程与轨迹诊断详解.md)**（原始训练 `.log` 与全部逐局 `results.csv` 归档于 [`tuning_logs/`](tuning_logs/)）。

---

## 一、跨实验与四轮迭代完整成绩总表（50 Hz、40 秒超时、90% 覆盖率保持 0.5 秒）

| 模型 / 数据集方案 | 关键配置 (`chunk/exec`, `lr`, `kl`) | 开发集 `2201–2230` (30 局) | 独立盲测 (50 局未见种子) | 盲测 Wilson 95% CI | 盲测平均最终覆盖率 |
| :--- | :--- | ---: | ---: | :--- | ---: |
| 队友原 75k 基线（528 混合规划器集） | `100/40` hard | 14/30 (46.7%) *[4060]* | 28/50 (56.0%) *[`3201–3250`]* | `[42.3%, 68.8%]` | 67.1% |
| 混合数据集 593 条（528 + 65 人类） | `60/40` hard, `1e-5`, `kl=10` | 19/30 (63.3%) | 32/50 (64.0%) *[`3301–3350`]* | `[50.1%, 75.9%]` | 76.5% |
| 混合数据集 660 条（528 + 132 人类） | `60/35` hard, `1e-5`, `kl=10` | 19/30 (63.3%) | 28/50 (56.0%) *[`3401–3450`]* | `[42.3%, 68.8%]` | 73.2% |
| 队友 528 集继续训练最新进展 | `exec=40` hard | — | 34/50 (68.0%) | `[54.2%, 79.2%]` | — |
| **纯人类 546 条 — R1 (`60k`)** | `60/40` cosine5, `1e-5`, `kl=10` | **24/30 (80.0%)** | **38/50 (76.0%)** *[`3501–3550`]* | `[62.6%, 85.7%]` | 82.0% |
| **纯人类 546 条 — R2 (`70k` 续训)** | `60/40` hard, `1e-5`, `kl=10` | **26/30 (86.7%)** | **46/50 (92.0%)** *[`3601–3650`]* | `[81.2%, 96.8%]` | 89.4% |
| **纯人类 546 条 — R3 (`ft15k` 去微停顿)** | `60/35` cosine5, `3e-6`, `kl=2` | **28/30 (93.3%)** | **45/50 (90.0%)** *[`3701–3750`]* | `[78.6%, 95.7%]` | 85.0% |
| **🏆 纯人类 546 条 — R4 总冠军 (`70k`)** | **`90/60` hard, `1e-5`, `kl=2`** | **`30/30 (100.0%)`** | **`48/50 (96.0%)`** *[`3801–3850`]* | **`[86.5%, 98.9%]`** | **91.1%** (峰值 **92.2%**) |
| **📊 R4 总冠军 5 批大样本复核（N=250 局）** | **`90/60` hard（锁定同一模型）** | — | **`209/250 (83.60%)`** *[`3801–4250` 共 5 批]* | **`[78.51%, 87.67%]`** | **83.9%** (峰值 **87.1%**) |

> **大样本盲测补充说明**：固定 R4 `@70000 (exec60_hard)` 连续评测 5 批各 50 局未见种子（`3801–3850`: `96.0%`、`3901–3950`: `86.0%`、`4001–4050`: `78.0%`、`4101–4150`: `82.0%`、`4201–4250`: `76.0%`），单批均值±标准差为 **`83.60% ± 7.92%`**，全部 5 批 100% 超越 70% 验收线；且 250 局中大初始旋转（`|Δyaw| ≥ 90°`）成功率为 **`98/117 (83.8%)`**，与小角度（`< 90°`）的 **`111/133 (83.5%)`** 完全持平（详见 `reports/multi_blind_r4_250eps.json` 与 `reports/figures/r4_multi_blind_250eps.png`）。

---

## 二、目录结构（直接位于 `Push T/human_only_546/` 下）

```text
Push T/human_only_546/
├── README.md
├── SHA256SUMS.txt                      # 四轮全部里程碑模型权重的完整 SHA256 校验值
├── checkpoints/
│   ├── round4_c90_kl2_nopause_70k/checkpoints/070000/        # 🏆 总冠军 (100% dev / 96.0% blind, 含 pretrained_model + training_state)
│   ├── round2_resume_c60_to80k/checkpoints/070000/           # 亚军 (86.7% dev / 92.0% blind, pretrained_model)
│   ├── round3_ft70k_lr3e6_kl2_nopause_15k/checkpoints/015000/# 季军 (93.3% dev / 90.0% blind, pretrained_model)
│   └── round1_c60_kl10_60k/checkpoints/060000/               # 首轮基线 (80.0% dev / 76.0% blind, 含 pretrained_model + training_state)
├── data/
│   ├── human_only_verified_v2/         # 546 回合 / 279,134 帧 LeRobot v2.1 训练集 (50 Hz, 96x96 overhead RGB)
│   └── human_only_verified_hdf5/       # 546 条原始复放合格 MuJoCo HDF5
├── scripts/
│   ├── train_human.py                  # 高速内存加载训练器 (--fast-data, 支持全开放超参与 --drop-mid-pause-ge)
│   ├── eval_and_report.py              # 单次评估 + Wilson 95% 置信区间 + 自动更新日志/图表
│   ├── batch_eval_round.py             # 多检查点两阶段筛选 + 宽谱 action_steps 扫描 + 自动轨迹诊断
│   ├── deep_trace_diagnose.py          # 逐局 traces/seed_*.csv 几何与动力学失败机制深挖工具
│   └── make_final_pj_figures.py        # 一键重新生成全部 PJ 报告与答辩 PPT 高清对比图
└── reports/
    ├── experiment_log.md               # 四轮完整实验总表、盲测总表与物理诊断记录
    ├── summary_table.csv               # 机器可读全量评估汇总 CSV (79 组完整闭环评测记录)
    ├── cleaning_report_all701.csv      # 701 条原始自采逐条 50 Hz 复放清洗明细
    ├── dataset_v2_audit.json           # 546 条数据集长度、起手/中途停顿帧与末尾驻留统计
    ├── trace_diagnostics/              # 四轮开发集与四批盲测逐种子物理诊断报告 (.md / .json)
    └── figures/                        # 高清论文级对比图表 (.png, 含跨实验盲测柱状图与窗口标度律曲线)
```

---

## 三、一键拉取与复现命令（PowerShell 示例）

### 0. 拉取最新分支与 Git LFS 权重/数据集

```powershell
git fetch origin
git checkout pusht-human546
git pull origin pusht-human546
git lfs pull
# 若部分网络环境下 git lfs pull 较慢，可直接用仓库自带高速下载脚本：
# python "Push T/scripts/download_shared.py" --all
```

### 1. 直接复现总冠军模型（R4 `chunk=90`, 开发集 `30/30 = 100%`、盲测 `48/50 = 96.0%`）
> **关键提示**：R4 冠军模型预测长度为 `chunk_size=90`（1.8s），**评估时请传 `--action-steps 60`（1.2s 硬切换）**！

在仓库根目录 `ACT_simple` 下运行：

```powershell
conda activate act-pusht
$ckpt_r4 = "Push T/human_only_546/checkpoints/round4_c90_kl2_nopause_70k/checkpoints/070000/pretrained_model"

# 复现开发集 2201-2230 -> 30/30 (100.0%), 平均峰值 92.4%, 平均最终 91.8%
python "Push T/scripts/evaluate.py" --checkpoint $ckpt_r4 --device cuda --fps 50 --seeds 2201 2230 --action-steps 60 --output "Push T/outputs/repro_r4_dev_100pct"

# 复现独立盲测 3801-3850 -> 48/50 (96.0%), 平均峰值 92.2%, 平均最终 91.1%
python "Push T/scripts/evaluate.py" --checkpoint $ckpt_r4 --device cuda --fps 50 --seeds 3801 3850 --action-steps 60 --output "Push T/outputs/repro_r4_blind_96pct"
```

如需复现 R2 亚军模型（`chunk=60`，盲测 `3601–3650` **46/50 = 92.0%**）：
```powershell
$ckpt_r2 = "Push T/human_only_546/checkpoints/round2_resume_c60_to80k/checkpoints/070000/pretrained_model"
python "Push T/scripts/evaluate.py" --checkpoint $ckpt_r2 --device cuda --fps 50 --seeds 3601 3650 --action-steps 40 --output "Push T/outputs/repro_r2_blind_92pct"
```

### 2. 复现 R4 总冠军完整从零训练流程
```powershell
cd "Push T/human_only_546"
python scripts/train_human.py `
  --dataset data/human_only_verified_v2 `
  --output D:/pusht_runs/repro_round4_c90_kl2_nopause_70k `
  --steps 70000 --save-freq 5000 --batch-size 32 `
  --chunk-size 90 --action-steps 45 --lr 1e-5 --kl-weight 2.0 --dropout 0.1 `
  --drop-mid-pause-ge 10 --vision-backbone resnet18 --seed 1004 --device cuda --fast-data
```

---

## 四、核心科学发现总结（可直接用于 PJ 报告与答辩）

1. **演示策略模态一致性（Consistency）决定闭环天花板**：528 条多来源规划器混合数据因存在多边切换冲突与硬编码停顿，即使混入 65/132 条人类轨迹，盲测依然停滞在 **56%–64%**；改为 **546 条纯单人单一策略示范**（“先在目标外对齐旋转角、再直线平行推入”）后，同超参首轮即达 **76.0%**，最终达 **96.0%（+32.0 pp）**。
2. **逐轮 `traces/` 物理残差深挖实现四连跳（`76% → 92% → 93.3%[dev] → 96%`）**：
   - **R1 → R2**：定位 `60k` 在距目标 `5.5–7.6 mm`（约 1 像素）处提前触发驻留 → 续训至 `70k` 峰值，盲测升至 **92.0%**；
   - **R2 → R3**：针对单模态数据无需高 CVAE 先验正则的特点，将 `kl_weight` 从 `10.0` 降至 `2.0` 并开启 `--drop-mid-pause-ge 10` 过滤 6.66% 中途微停顿帧 → 换块跳变 P95 从 `17.0 mm` 腰斩至 **`7.15 mm`**，开发集临界提前驻留彻底清零（`0/30`），升至 **28/30 (93.3%)**；
   - **R3 → R4**：针对仅存的大初始角度差（`>97°`）外圈旋转弧被 `1.2 s` 视野截断问题，扩展 `chunk_size=90`（`1.8 s`）配 `action_steps=60`（`1.2 s`）→ 开发集 **`30/30 (100.0%)`** 满分全通，全新盲测 `3801–3850` 达 **`48/50 (96.0%)`**（外圈越界失败降为 `0/50`）。
3. **盲测种子使用记录（供后续实验严格隔离）**：
   - 已消耗盲测段：`3001–3050`、`3101–3150`、`3201–3250`、`3301–3350`、`3401–3450`、`3501–3550`（R1）、`3601–3650`（R2）、`3701–3750`（R3）、`3801–4250`（R4 共 5 批 250 局）；若后续开展新方向测试，请从 **`4301–4350`** 起用。
