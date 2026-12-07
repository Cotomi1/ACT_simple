# Lift 扩展实验总览：数据增强、残差强化学习与双视角动态门控

本分支（`lift-aug-rl-gate`）在主分支 `main` 的 Lift 基线与共享 10k 权重基础上，完成了三项独立且互补的改进实验，并统一升级了闭环评估口径：在沿用“首次抬起（> 4 cm）”的基础上，补齐了**持续抬起 0.5 秒（连续 10 个 20 Hz 控制步）**、**达到持续抬起所用步数中位数**、**普通摆位 + 扩大摆位（外圈压力测试）双分布配对评测**，以及初态 SHA-256 哈希核验。

> **文件体积说明**：本分支仅归档实验代码、协议配置、逐局 CSV/JSON 统计、图表 PNG、精选诊断对比视频及 279 KB 纯视觉残差 Actor 权重（总计约 9 MB）。超过 200 MB 的 `.safetensors` 模型权重与增强 `.parquet` 数据集未纳入 Git，所有文件哈希与复现命令均记录在对应实验文档中；如需大权重可按需通过网盘或 Release 同步。

---

## 一、三项实验核心结论速览

| 实验主线 | 起点与设置 | 核心演进与发现 | 最终盲测结果（持续抬起 0.5 秒） |
|---|---|---|---|
| **1. 失败导向数据增强（DAgger + 脚本专家）** | 共享 10k 权重续训 | 首轮固定第 65 步接管 + 偏硬脚本 20 条，扩大摆位反而跌 2%（81→79）；通过物理接触归因与并排视频诊断锁定三大病灶后，改为**动态早期接管（中位数第 44 步）+ 按 200 条人类示范校准柔化速度 + 四象限均衡 48 条**。 | 普通：**99 → 100/100**；扩大：**82 → 90/100（较未续训 +8%，较原数据续训 +22%，救 13 丢 5）**；代价是共同成功回合慢 9 步（典型速度–精度权衡）。 |
| **2. 纯视觉残差强化学习（Residual SAC）** | 冻结共享 10k 权重 | 首轮对称高维视觉 SAC 跌 6%（83→77），次轮无预热非对称 SAC 触发“静置方块白嫖抬升分 + 第 200 步截断掩码 + 夹爪翻号”三处实现 Bug 导致塌缩（86→62）；**B2 版全面修复（Critic 独立预热 + 25% 基线锚定 + 净抬升奖励 + 200 步终止掩码 + 位姿限幅 0.10/0.05 并锁夹爪）**，推理期剥离 Critic 保持 100% 纯视觉。 | 32k 全周期零崩盘（开发集 59/60, 52/60）；全新盲测普通 **99 → 98/100**，扩大 **88 → 91/100（首次抬起 89 → 93/100，救 6 丢 3）**，且**共同成功用时差 0 步（无降速代价）**。 |
| **3. 双视角动态门控 ACT（从零训练）** | 原版 ACT vs. 动态门控 ACT（同种子、同样本序、`bf16` 从零训 10k） | 在两路视觉特征送入 Transformer 前加入轻量级动态门控（仅增 ~20 万参数，+0.39%，初始化对齐 `(1, 1)`）。模型从零自学出符合直觉的四阶段权重切换：靠近时第三人称/腕部约 **1.38 / 0.62** → 抬起保持时交叉为 **0.95 / 1.05**。 | 1,200 局盲测 **6/6 条件全胜**：无遮挡普通 **97 → 98**、扩大 **47 → 51**；单相机遮挡显著占优，其中**普通遮挡腕部 56 → 70/100（+14%，McNemar $p=0.0026$）**、**扩大遮挡第三人称 11 → 20/100**。 |

---

## 二、分项详细成绩与档案导航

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

## 三、目录与脚本索引

- **数据增强相关**：`correction.py`、`diagnose_correction.py`、`render_correction_cases.py`、`calibrate_correction.py`、`correction_v2.py`、`augment_data.py`、`summarize_correction.py`、`summarize_collection_v2.py`
- **残差强化学习相关**：`residual_lift.py`、`asymmetric_residual_lift.py`、`asymmetric_residual_b2.py`、`evaluate_asymmetric_b2.py`、`select_residual.py`
- **双视角动态门控相关**：`dynamic_view_act.py`、`evaluate_dynamic_view_act.py`、`run_dynamic_view_study.py`、`report_dynamic_view_study.py`
- **队友推荐权重与指数融合接入**：`Lift/temporal_ensemble.py`、`Lift/infer.py`（`--overlap-ensemble`）、`evaluate_final_lift.py`
- **协议快照**：`*_protocol.json`
