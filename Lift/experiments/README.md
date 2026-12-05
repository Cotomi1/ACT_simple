# Panda Lift 实验结果

本页汇总 Lift 的训练进度、评估种子和推理消融。各目录保留已有的逐回合记录、汇总、图表、训练日志及复现脚本；新实验权重和二进制续训状态不随此归档发布。推理复现需要另外取得对应权重，或用归档的训练脚本重新训练。部分旧脚本记录了本机路径，在其他机器上请按实际目录调整。

## 训练步数与闭环成功率

各轮从第 0 步开始训练 ACT，沿用相同的 Panda Lift 示范数据和训练配置。主要评估固定 `n_action_steps=100`、20 Hz、每回合最多 200 步；种子 `42、7、123、2025、2026` 各生成 50 个场景。各权重使用相同初始状态，综合成功率按成功数除以 250 计算。

| 训练实验 | 保存点与综合成功率 | 结果文件 |
| --- | --- | --- |
| 0–20,000 步 | 5,000：97.2%；10,000：89.2%；15,000：90.8%；20,000：89.2% | [种子 42](../outputs/act_lift_20k/evaluation_summary.csv) · [其余四个种子](../outputs/act_lift_20k/seed_eval_7_123_2025_2026/summary.csv) · [逐步 loss](../outputs/act_lift_20k/loss.csv) |
| 0–7,000 步 | 3,000：74.0%；4,000：92.0%；5,000：96.8%；6,000：90.4%；7,000：76.8% | [汇总](../outputs/act_lift_7k_fine/evaluation_summary.csv) · [图表](../outputs/act_lift_7k_fine/early_checkpoint_success.png) |
| 0–5,200 步 | 4,800：61.6%；4,900：74.8%；5,000：97.2%；5,100：73.2%；5,200：73.2% | [汇总](../outputs/act_lift_5200_fine/evaluation_summary.csv) · [左右布局图](../outputs/act_lift_5200_fine/fine_checkpoint_success.png) |
| 0–5,100 步，每隔 20 步采样 | 4,900–5,100 的 11 组权重中，5,000 步最高（95.6%），5,060 步最低（47.6%） | [汇总](../outputs/act_lift_5100_dense/evaluation_summary.csv) · [图表](../outputs/act_lift_5100_dense/dense_checkpoint_success.png) |
| 0–3,700 步 | 3,300：44.8%；3,400：88.8%；3,500：65.2%；3,600：86.4%；3,700：54.8% | [汇总](../outputs/act_lift_3700_fine/evaluation_summary.csv) · [图表](../outputs/act_lift_3700_fine/checkpoint_success.png) |

0–20,000 步训练的[曲线图](../outputs/act_lift_20k/training_and_success.png)使用首轮种子 42 的 50 个场景；表中该行汇总了全部五个种子。另有[跨种子对比图](../../Visualization/Plots/lift_seed_comparison.png)与[帕累托前沿图](../../Visualization/Plots/lift_pareto.png)，后者是当时 14 个评估点的快照，未包含后续加密采样和 3,300–3,700 步实验。

3,300–3,700 步区间在相邻的 100 步之间最大变化为 44.0 个百分点，4,800–5,200 步区间为 24.0 个百分点。强波动不局限于 5,000 步附近；训练 loss 平稳下降也无法保证闭环成功率平稳提升。

### 10 个新种子复测

对 0–5,100 步实验的同一批 11 组权重使用 500 个新场景，每个新种子 50 个场景。5,000 步仍最高（459/500，91.8%），4,920 步为 89.6%，5,060 步为 46.2%。见[汇总](../outputs/act_lift_5100_dense/new_seeds_10/evaluation_summary.csv)、[逐回合结果](../outputs/act_lift_5100_dense/new_seeds_10/evaluation_episodes.csv)和[图表](../outputs/act_lift_5100_dense/new_seeds_10/dense_checkpoint_new_seeds.png)。

## 推理设置消融

三组实验固定同一轮训练的 5,000 和 10,000 步权重、相同 250 个初始场景及 200 步上限。下表每个单元格的前后两个百分比分别对应 5,000 与 10,000 步权重。

| 设置 | 长度 10 | 长度 20 | 长度 40 | 长度 100 |
| --- | ---: | ---: | ---: | ---: |
| [20 Hz 基线](action_step/README.md) | 98.8% / 99.6% | 99.6% / 99.2% | 96.8% / 91.2% | 97.2% / 89.2% |
| [50 Hz](frequency/README.md) | 96.8% / 97.2% | 16.8% / 6.8% | 0% / 0% | 0% / 0% |
| [20 Hz、50% 窗口重叠时序集成](temporal_ensembling/README.md) | 98.8% / 100% | 100% / 100% | 99.2% / 95.6% | 97.2% / 89.2% |

50 Hz 仍使用 200 步，因此仿真时长上限从 10 秒缩至 4 秒。时序集成每隔半个预测窗口重新规划，结果同时包含重规划间隔和动作融合的影响。见[20 Hz 基线与时序集成对比图](temporal_ensembling/results/temporal_ensembling_comparison.png)。

最早的单权重示例单独保留在 [Visualization](../../Visualization/README.md)：共享 10,000 步权重在种子 42 的 50 个回合中成功 43 次（86%）。它与上表的 10,000 步权重来自不同训练批次。
