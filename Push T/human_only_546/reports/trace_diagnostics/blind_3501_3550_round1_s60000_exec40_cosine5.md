# Deep Trace Diagnosis: `blind_3501_3550_round1_s60000_exec40_cosine5`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_3501_3550_round1_c60_kl10_60k_s60000_exec40_cosine5`
- **总体成绩**: **38/50 (76.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `17/26 (65.4%)` vs 小角度差 (`< 90°`): `21/24 (87.5%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `30.24°` vs 失败局 `57.76°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `137.32` 帧 vs 失败局 `540.83` 帧
- **接触后换块跳变 P95 均值**: 成功局 `14.67 mm` vs 失败局 `15.72 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `policy_stalled_hesitation` | 7 | `3501, 3503, 3525, 3526, 3527, 3529, 3535` |
| `failed_outer_yaw_alignment` | 3 | `3515, 3523, 3546` |
| `overshoot_pushed_off_goal` | 1 | `3520` |
| `pushed_away_after_partial_align` | 1 | `3540` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 3501 | `policy_stalled_hesitation` | 126.5mm / 64.0° (near_left) | 3.4° | 89.66% → 89.66% | 5.4mm / 0.3° | 61 | 902 | 0.98% |
| 3503 | `policy_stalled_hesitation` | 137.1mm / 60.9° (near_left) | 4.5° | 88.45% → 85.99% | 1.4mm / 7.3° | 80 | 307 | 9.52% |
| 3515 | `failed_outer_yaw_alignment` | 128.3mm / 100.0° (near_right) | 未进圈 | 4.31% → 0.0% | 343.0mm / 144.8° | 51 | 0 | 4.31% |
| 3520 | `overshoot_pushed_off_goal` | 122.1mm / 114.2° (far_right) | 6.0° | 90.47% → 80.3% | 8.5mm / 5.0° | 115 | 240 | 11.45% |
| 3523 | `failed_outer_yaw_alignment` | 114.4mm / 100.1° (far_left) | 未进圈 | 0.0% → 0.0% | 237.0mm / 81.6° | 64 | 19 | 0.0% |
| 3525 | `policy_stalled_hesitation` | 100.9mm / 154.5° (far_left) | 115.8° | 87.79% → 87.78% | 6.6mm / 1.0° | 76 | 1383 | 23.83% |
| 3526 | `policy_stalled_hesitation` | 134.1mm / 153.6° (far_left) | 56.2° | 48.0% → 47.99% | 28.9mm / 19.2° | 23 | 338 | 3.44% |
| 3527 | `policy_stalled_hesitation` | 126.7mm / 118.9° (far_left) | 126.6° | 77.55% → 77.54% | 12.5mm / 1.8° | 98 | 1202 | 29.1% |
| 3529 | `policy_stalled_hesitation` | 92.4mm / 130.0° (near_right) | 90.9° | 89.99% → 89.99% | 4.9mm / 1.0° | 48 | 1347 | 15.61% |
| 3535 | `policy_stalled_hesitation` | 132.7mm / 154.0° (far_left) | 58.7° | 54.93% → 53.62% | 20.1mm / 16.6° | 27 | 752 | 3.68% |
| 3540 | `pushed_away_after_partial_align` | 151.9mm / 163.8° (far_right) | 未进圈 | 32.53% → 0.0% | 281.2mm / 123.7° | 64 | 0 | 32.53% |
| 3546 | `failed_outer_yaw_alignment` | 169.0mm / 35.2° (far_right) | 未进圈 | 5.99% → 0.0% | 237.3mm / 93.3° | 30 | 0 | 5.99% |
