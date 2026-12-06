# Lift B2 非对称残差 SAC

## 训练与验证

- 离线回放包含 32 局普通零残差、96 局扩大零残差，另有 24 局平滑扰动，共 12,724 个转移。
- Critic 独立更新 2,000 次。Actor 权重哈希保持一致。Critic 对留出轨迹折扣回报的平均绝对误差为 4.974 → 0.842。
- 在线训练 32,000 步，每批 25% 来自固定基线回放。冻结共享 ACT，视觉刷新 20 Hz，折扣因子 0.95。第 200 步失败作为有限回合终点。
- 最终推理只加载 400 维视觉 Actor，输出六维有界位姿残差。夹爪动作沿用 ACT。

## 独立开发集

| 模型 | 普通持续抬起 / 60 | 扩大持续抬起 / 60 |
|---|---:|---:|
| 共享 10k | 59 | 51 |
| 上一版 24k | 55 | 44 |
| B2 8000 步 | 59 | 50 |
| B2 16000 步 | 59 | 52 |
| B2 24000 步 | 59 | 52 |
| B2 32000 步 | 59 | 51 |

选中 16,000 步 Actor，普通摆位达到 58/60 的优先门槛。检查点在盲测启动前写入选模记录。

## 全新配对盲测

| 摆位 | 首次抬起，10k → B2 | 持续抬起，10k → B2 | 持续抬起中位步数，10k → B2 | 共同成功局中位步差 | 首次抬起救回 / 丢失 | 持续抬起救回 / 丢失 |
|---|---:|---:|---:|---:|---:|---:|
| 普通 | 99 → 98 | 99 → 98 | 53 → 52.0 | 0.0 | 0 / 1 | 0 / 1 |
| 扩大 | 89 → 93 | 88 → 91 | 57.0 → 56 | 0 | 6 / 2 | 6 / 3 |

每种摆位 100 局，共同成功局的步差按 B2 减共享 10k 计算，每步 0.05 秒。
逐局数据位于 `eval_shared_*` 和 `eval_residual_*`，完整配对统计见 `comparison.json`。
使用同一组预训练权重、一次在线训练和两个锁定摆位样本。B2 联合比较预热、锚定、奖励与动作约束。

## 复现

在 WSL 的 ACT_simple 仓库根目录运行。复现使用新的输出目录。

```bash
source ~/.venvs/final-pj-lift-augmentation/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1
out=../residual_asymmetric_v2_reproduction
mkdir -p "$out"
python Lift/experiments/asymmetric_residual_b2.py smoke
python Lift/experiments/asymmetric_residual_b2.py collect --output "$out/offline"
python Lift/experiments/asymmetric_residual_b2.py train --offline "$out/offline" --output "$out/train"
python Lift/experiments/evaluate_asymmetric_b2.py "$out" \
    --prior ../residual_asymmetric_results/train/actor_24000.pt --workers 6
```
