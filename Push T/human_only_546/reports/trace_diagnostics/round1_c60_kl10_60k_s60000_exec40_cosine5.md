# Deep Trace Diagnosis: `round1_c60_kl10_60k_s60000_exec40_cosine5`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\round1_c60_kl10_60k\eval_dev_060000_exec40_cosine5`
- **总体成绩**: **24/30 (80.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `15/18 (83.3%)` vs 小角度差 (`< 90°`): `9/12 (75.0%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `58.92°` vs 失败局 `62.25°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `84.12` 帧 vs 失败局 `322.0` 帧
- **接触后换块跳变 P95 均值**: 成功局 `19.06 mm` vs 失败局 `18.11 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `policy_stalled_hesitation` | 3 | `2202, 2206, 2220` |
| `mid_push_stalled_far_from_goal` | 2 | `2208, 2221` |
| `failed_outer_yaw_alignment` | 1 | `2228` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 2202 | `policy_stalled_hesitation` | 155.2mm / 125.2° (far_left) | 1.0° | 85.12% → 85.12% | 7.6mm / 0.3° | 63 | 364 | 12.1% |
| 2206 | `policy_stalled_hesitation` | 114.4mm / 162.2° (far_right) | 176.5° | 89.47% → 89.47% | 5.5mm / 0.5° | 197 | 643 | 55.58% |
| 2208 | `mid_push_stalled_far_from_goal` | 114.6mm / 31.7° (near_right) | 3.1° | 33.94% → 33.93% | 57.9mm / 2.8° | 37 | 76 | 0.02% |
| 2220 | `policy_stalled_hesitation` | 131.0mm / 95.8° (far_right) | 68.4° | 85.67% → 85.67% | 7.6mm / 0.9° | 59 | 849 | 24.59% |
| 2221 | `mid_push_stalled_far_from_goal` | 170.0mm / 26.8° (near_left) | 未进圈 | 3.32% → 0.0% | 310.9mm / 7.9° | 35 | 0 | 3.32% |
| 2228 | `failed_outer_yaw_alignment` | 153.6mm / 44.7° (far_right) | 未进圈 | 0.0% → 0.0% | 321.0mm / 83.2° | 34 | 0 | 0.0% |
