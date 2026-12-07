# Lift 扩展实验总览：数据增强、残差强化学习与双视角动态门控

本分支（`lift-aug-rl-gate`）完成了 Lift 方向的三项独立扩展实验，并在最终确认团队统一基线（**队友最终推荐权重 + 20 Hz + 网络输出 100 步保留前 20 步 + 每 10 步重观测 + 指数融合 0.01**）后，将三项改进全部对齐到该新基线上完成了同初态配对盲测。所有评测均统一补齐了**持续抬起 0.5 秒（连续 10 步）**、**持续抬起用时中位数**、**普通摆位 + 扩大摆位（外圈压力测试）双分布配对**以及初态 SHA-256 哈希核验。

> **文件体积说明**：本分支仅归档实验代码、协议配置、逐局 CSV/JSON 统计、图表 PNG、精选诊断对比视频及 279 KB 纯视觉残差 Actor 权重（总计约 10 MB）。超过 200 MB 的 `.safetensors` 模型权重与增强 `.parquet` 数据集未纳入 Git，所有文件哈希与复现命令均记录在对应实验文档中；如需大权重可按需通过网盘或 Release 同步。

---

## 一、最终统一基线对齐总览（推荐直接用于最终报告与答辩）

以下全部结果均在最终统一推理策略（**20 Hz、保留 20 步、每 10 步重观测、指数融合 0.01**）下测得。归档目录：[results_archive/5_aligned_final_baseline](results_archive/5_aligned_final_baseline)。

### 1. 第 1 项（纠错数据增强）与第 2 项（B2 纯视觉残差 SAC）同初态配对对比
共用全新锁定的普通 100 局 + 扩大 100 局初态（表中每格为**首次抬起 / 持续抬起 0.5 秒 / 持续抬起用时中位数**）：

| 方案（统一 20/10 指数融合） | 普通摆位 (100 局) | **扩大摆位 (100 局)** | 较未续训推荐基线（扩大持续） |
|---|---:|---:|---|
| 未续训队友推荐基线 | 100 / 100 / 49 步 | 86 / **84** / 51 步 | — |
| 原始 200 条示范续训 | 100 / 100 / 52 步 | 85 / 85 / 54 步 | 救 7 丢 6（$p=1.0$） |
| **第 1 项：加 48 条柔化纠错续训** | **100 / 100** / 57 步 | **94 / 93** / 65 步 | **+9%（救 13 丢 4，$p=0.0490$ 显著）** |
| **第 2 项：推荐权重 + 重训 B2 残差（32k）** | **100 / 100 / 49 步** | **93 / 93 / 52 步** | **+9%（救 10 丢 1，$p=0.0117$ 显著）** |

- **数据增强（对齐版）**：[README.md](results_archive/5_aligned_final_baseline/1_data_augmentation/README.md) · [comparison.json](results_archive/5_aligned_final_baseline/1_data_augmentation/comparison.json)
- **B2 残差 SAC（对齐版）**：[README.md](results_archive/5_aligned_final_baseline/2_residual_rl_b2/README.md) · [comparison.json](results_archive/5_aligned_final_baseline/2_residual_rl_b2/comparison.json) · [选中 32k 纯视觉 Actor 权重（279 KB）](results_archive/5_aligned_final_baseline/2_residual_rl_b2/train/actor_32000.pt)
- **核心对比发现**：两项改进在完全相同的困难外圈测试集上**均统计显著提升 +9 个百分点至 93/100**，同时普通摆位保持 100/100 零退化；其中**纠错增强通过改变整体节奏换取容错（慢 9 步）**，而**B2 残差在冻结原策略基础上仅做微幅位姿纠偏（配对步差 0 步，较纠错增强快 9 步 / 0.45 秒，且仅丢 1 局）**。

### 2. 第 3 项（双视角动态门控 ACT）切 20/10 指数融合复测
直接使用已有从零训练的 10k 原版 ACT 与 10k 动态门控 ACT（仅增 0.39% 参数），统一切换为 20/10 指数融合（表中为**持续抬起 0.5 秒成功数，原版 → 门控**，每格 100 局）：

| 相机条件 | 普通摆位 (100 局) | 扩大摆位 (100 局) |
|---|---:|---:|
| 无遮挡 | 99 → 97 | 47 → **53（+6%）** |
| 遮挡第三人称 | 68 → 61 | 21 → 18 |
| **遮挡腕部** | **56 → 76（+20%）** | **23 → 30（+7%）** |

- **档案与新图**：[README.md](results_archive/5_aligned_final_baseline/3_dynamic_view_gating/README.md) · [comparison.json](results_archive/5_aligned_final_baseline/3_dynamic_view_gating/comparison.json) · [四阶段门控权重曲线](results_archive/5_aligned_final_baseline/3_dynamic_view_gating/gate_phase_curves.png)
- **机理洞察**：在 20/10 更密集的重观测下，门控在靠近中段将第三人称权重拉至约 **1.55**、腕部压低至约 **0.45**，抓取时交叉至 `1.0/1.0`，抬起保持阶段转为腕部略占优（**1.07 / 0.93**）。由于靠近阶段腕部权重被压低一半以上，**遮挡腕部时黑屏噪声天然被大幅衰减（普通摆位暴涨 +20%）**；而因训练未加入 Camera Dropout，遮挡第三人称时黑屏分支仍被放大，构成清晰的机理分析与后续改进方向。

---

## 二、此前基于“共享 10k + 20 步直执行”基线的完整探索与排障记录

以下记录了三项改进从首轮失败诊断到针对性迭代优化的完整过程，全部历史归档均原样保留：

| 实验主线 | 起点与设置 | 核心演进与发现 | 该阶段盲测结果（持续抬起 0.5 秒） |
|---|---|---|---|
| **1. 失败导向数据增强（DAgger + 脚本专家）** | 共享 10k 权重续训 | 首轮固定第 65 步接管 + 偏硬脚本 20 条，扩大摆位反而跌 2%（81→79）；通过物理接触归因与并排视频诊断锁定三大病灶后，改为**动态早期接管（中位数第 44 步）+ 按 200 条人类示范校准柔化速度 + 四象限均衡 48 条**。 | 普通：**99 → 100/100**；扩大：**82 → 90/100（较未续训 +8%，较原数据续训 +22%，救 13 丢 5）**；代价是共同成功回合慢 9 步（典型速度–精度权衡）。 |
| **2. 纯视觉残差强化学习（Residual SAC）** | 冻结共享 10k 权重 | 首轮对称高维视觉 SAC 跌 6%（83→77），次轮无预热非对称 SAC 触发“静置方块白嫖抬升分 + 第 200 步截断掩码 + 夹爪翻号”三处实现 Bug 导致塌缩（86→62）；**B2 版全面修复（Critic 独立预热 + 25% 基线锚定 + 净抬升奖励 + 200 步终止掩码 + 位姿限幅 0.10/0.05 并锁夹爪）**，推理期剥离 Critic 保持 100% 纯视觉。 | 32k 全周期零崩盘（开发集 59/60, 52/60）；全新盲测普通 **99 → 98/100**，扩大 **88 → 91/100（首次抬起 89 → 93/100，救 6 丢 3）**，且**共同成功用时差 0 步（无降速代价）**。 |
| **3. 双视角动态门控 ACT（从零训练）** | 原版 ACT vs. 动态门控 ACT（同种子、同样本序、`bf16` 从零训 10k） | 在两路视觉特征送入 Transformer 前加入轻量级动态门控（仅增 ~20 万参数，+0.39%，初始化对齐 `(1, 1)`）。模型从零自学出符合直觉的四阶段权重切换：靠近时第三人称/腕部约 **1.38 / 0.62** → 抬起保持时交叉为 **0.95 / 1.05**。 | 1,200 局盲测 **6/6 条件全胜**：无遮挡普通 **97 → 98**、扩大 **47 → 51**；单相机遮挡显著占优，其中**普通遮挡腕部 56 → 70/100（+14%，McNemar $p=0.0026$）**、**扩大遮挡第三人称 11 → 20/100**。 |

---

## 三、分项详细档案导航

### 1. 失败导向数据增强（A1 诊断 + A2 优化）
- 详细报告：[纠错示范实验.md](纠错示范实验.md) · [动态纠错优化.md](动态纠错优化.md)
- 归档数据：[results_archive/1_data_augmentation](results_archive/1_data_augmentation)
  - A1 失败物理归因与 9 段同初态并排对比视频（MP4）：[v1/diagnosis_wide](results_archive/1_data_augmentation/v1/diagnosis_wide)
  - A2 人类速度分阶段标定：[v2/human_speed.json](results_archive/1_data_augmentation/v2/human_speed.json)
  - A2 三方配对统计（含未续训共享 10k 对照）：[v2/comparison_with_shared.json](results_archive/1_data_augmentation/v2/comparison_with_shared.json)

| A2 测试摆位（各 100 新初态） | 未续训共享 10k | 原数据续训 1,400 步 | 加新版纠错续训 1,400 步 |
|---|---:|---:|---:|
| 普通（首次 / 持续 0.5 秒 / 中位步数） | 99 / 99 / 54 | 99 / 99 / 50 | **100 / 100** / 62.5 |
| 扩大（首次 / 持续 0.5 秒 / 中位步数） | 83 / 82 / 56.5 | 69 / 68 / 53（$p=0.0066$ 退化） | **90 / 90** / 72（较未续训 +8%，较原续训 +22%） |

---

### 2. 纯视觉残差强化学习（对称 → 非对称排障 → B2 修复版）
- 详细报告：[残差强化学习.md](残差强化学习.md) · [非对称残差强化学习.md](非对称残差强化学习.md) · [B2 实验记录](results_archive/2_residual_rl/v3_asymmetric_b2/README.md)
- 归档数据：[results_archive/2_residual_rl](results_archive/2_residual_rl)
  - B2 盲测统计：[v3_asymmetric_b2/comparison.json](results_archive/2_residual_rl/v3_asymmetric_b2/comparison.json)
  - B2 选中的 16k 纯视觉残差 Actor 权重（279 KB）：[v3_asymmetric_b2/train/actor_16000.pt](results_archive/2_residual_rl/v3_asymmetric_b2/train/actor_16000.pt)

| B2 盲测摆位（各 100 新初态） | 首次抬起 (10k → B2) | 持续抬起 0.5 秒 (10k → B2) | 救回 / 丢失（持续） | 共同成功步差 |
|---|---:|---:|---:|---:|
| 普通 | 99 → 98 | 99 → 98 | 0 / 1 | 0 步 |
| 扩大 | 89 → **93** | 88 → **91** | **6 / 3**（$p=0.508$） | 0 步 |

---

### 3. 双视角动态门控 ACT（从零训练 + 单相机遮挡鲁棒性）
- 详细报告：[3_dynamic_view_gating/README.md](results_archive/3_dynamic_view_gating/README.md)
- 可视化图表与作图数据：
  - 四阶段门控权重变化曲线：[gate_phase_curves.png](results_archive/3_dynamic_view_gating/gate_phase_curves.png) · [gate_phase_curves.csv](results_archive/3_dynamic_view_gating/gate_phase_curves.csv)
  - 训练与闭环收敛对比曲线：[convergence.png](results_archive/3_dynamic_view_gating/convergence.png)
  - 完整 1,200 局盲测统计：[comparison.json](results_archive/3_dynamic_view_gating/comparison.json)

| 摆位 · 相机条件（各 100 新初态） | 首次抬起 (原版 → 门控) | 持续抬起 0.5 秒 (原版 → 门控) | 救回 / 丢失（持续） |
|---|---:|---:|---:|
| 普通 · 无遮挡 | 97 → **98** | 97 → **98** | 2 / 1 |
| 普通 · 遮挡第三人称 | 56 → **64** | 56 → **64** | 27 / 19 |
| 普通 · 遮挡腕部 | 57 → **72** | 56 → **70** | **17 / 3（$p=0.0026$）** |
| 扩大 · 无遮挡 | 47 → **52** | 47 → **51** | 9 / 5 |
| 扩大 · 遮挡第三人称 | 13 → **20** | 11 → **20** | 14 / 5 |
| 扩大 · 遮挡腕部 | 21 → **28** | 21 → **28** | 11 / 4 |

---

### 4. 队友最终推荐权重接入与 20/10 指数融合 2×2 对照
- 详细报告：[4_teammate_final_recommended/README.md](results_archive/4_teammate_final_recommended/README.md)
- 归档数据：[comparison.json](results_archive/4_teammate_final_recommended/comparison.json) · [protocol.json](results_archive/4_teammate_final_recommended/protocol.json) · [integration_check.log](results_archive/4_teammate_final_recommended/integration_check.log)
- 推理入口已整合：`Lift/temporal_ensemble.py` 与 `Lift/infer.py --overlap-ensemble`（20 Hz、网络输出 100 步截留前 20 步、每 10 步重观测、指数衰减系数 0.01 重叠融合）。
- 复用 B2 的普通、扩大摆位各 100 个锁定初态（逐局核对初态哈希），表中每格依次为**首次抬起 / 持续抬起 0.5 秒 / 持续抬起用时中位数**：

| 模型与执行方式 | 普通摆位 (100 局) | 扩大摆位 (100 局) |
|---|---:|---:|
| **队友推荐权重 + 20/10 指数融合** | **100 / 100 / 50 步** | **89 / 89 / 54 步** |
| 队友推荐权重 + 20 步直执行 | 99 / 99 / 50 步 | 84 / 81 / 54 步 |
| 共享 10k + 20/10 指数融合 | 100 / 100 / 54 步 | 91 / 89 / 57 步 |
| 共享 10k + 20 步直执行 | 99 / 99 / 53 步 | 89 / 88 / 57 步 |
| B2 纯视觉残差（20 步直执行） | 98 / 98 / 52 步 | **93 / 91 / 56 步** |

> 关键发现：① 同一队友权重下，20/10 指数融合将扩大摆位持续抬起从 **81% 提升至 89%（+8%，救 10 丢 2）** 且零降速代价；② 同样套用 20/10 指数融合时，队友权重与共享 10k 成功率持平（100% / 89%），但队友权重整体快 **4 步（0.20 秒）**；③ 未叠加指数融合的 B2 残差方案在同一外圈测试集上达 **91/100（首次抬起 93/100）**，体现推理融合与训练/残差改进的互补性。

---

## 四、目录与脚本索引

- **数据增强相关**：`correction.py`、`diagnose_correction.py`、`render_correction_cases.py`、`calibrate_correction.py`、`correction_v2.py`、`augment_data.py`、`finetune_recommended_lift.py`、`summarize_correction.py`、`summarize_collection_v2.py`
- **残差强化学习相关**：`residual_lift.py`、`asymmetric_residual_lift.py`、`asymmetric_residual_b2.py`、`evaluate_asymmetric_b2.py`、`evaluate_b2_aligned.py`、`select_residual.py`
- **双视角动态门控相关**：`dynamic_view_act.py`、`evaluate_dynamic_view_act.py`、`run_dynamic_view_study.py`、`report_dynamic_view_study.py`
- **队友推荐权重与统一基线对齐**：`Lift/temporal_ensemble.py`、`Lift/infer.py`（`--overlap-ensemble`）、`evaluate_final_lift.py`、`align_act_study.py`
- **协议快照**：`*_protocol.json`
