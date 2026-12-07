# Deep Trace Diagnosis: `blind_4001_4050_round4_s70000_exec60_hard`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_4001_4050_round4_c90_kl2_nopause_s70000_exec60_hard`
- **总体成绩**: **39/50 (78.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `23/29 (79.3%)` vs 小角度差 (`< 90°`): `16/21 (76.2%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `22.05°` vs 失败局 `44.11°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `46.23` 帧 vs 失败局 `205.09` 帧
- **接触后换块跳变 P95 均值**: 成功局 `20.96 mm` vs 失败局 `30.38 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `pushed_away_after_partial_align` | 3 | `4001, 4017, 4020` |
| `policy_stalled_hesitation` | 2 | `4027, 4046` |
| `near_goal_yaw_misaligned` | 2 | `4042, 4045` |
| `near_goal_coupled_pose_residual` | 1 | `4005` |
| `overshoot_pushed_off_goal` | 1 | `4010` |
| `mid_push_stalled_far_from_goal` | 1 | `4047` |
| `failed_outer_yaw_alignment` | 1 | `4049` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 4001 | `pushed_away_after_partial_align` | 130.4mm / 159.5° (far_right) | 176.4° | 55.24% → 55.24% | 24.7mm / 118.5° | 58 | 20 | 23.33% |
| 4005 | `near_goal_coupled_pose_residual` | 159.3mm / 46.5° (near_right) | 8.4° | 87.28% → 86.82% | 7.6mm / 0.4° | 170 | 93 | 73.12% |
| 4010 | `overshoot_pushed_off_goal` | 171.5mm / 44.0° (near_right) | 0.8° | 89.74% → 0.0% | 371.0mm / 4.0° | 154 | 197 | 89.74% |
| 4017 | `pushed_away_after_partial_align` | 141.5mm / 49.0° (near_right) | 88.0° | 48.81% → 0.0% | 323.7mm / 169.5° | 126 | 0 | 48.81% |
| 4020 | `pushed_away_after_partial_align` | 150.1mm / 153.6° (far_right) | 未进圈 | 32.24% → 0.0% | 325.3mm / 144.8° | 96 | 0 | 32.24% |
| 4027 | `policy_stalled_hesitation` | 125.2mm / 109.8° (far_left) | 32.0° | 88.33% → 88.33% | 5.6mm / 1.0° | 48 | 844 | 10.24% |
| 4042 | `near_goal_yaw_misaligned` | 118.3mm / 85.9° (near_right) | 0.2° | 87.4% → 83.22% | 2.7mm / 8.1° | 138 | 111 | 44.92% |
| 4045 | `near_goal_yaw_misaligned` | 153.2mm / 121.2° (far_right) | 73.7° | 87.66% → 83.41% | 6.8mm / 8.9° | 127 | 15 | 50.54% |
| 4046 | `policy_stalled_hesitation` | 94.7mm / 68.9° (near_right) | 3.4° | 88.29% → 88.28% | 6.0mm / 0.1° | 79 | 839 | 9.3% |
| 4047 | `mid_push_stalled_far_from_goal` | 120.0mm / 146.8° (near_right) | 14.1° | 35.02% → 35.02% | 48.2mm / 3.8° | 79 | 137 | 2.36% |
| 4049 | `failed_outer_yaw_alignment` | 158.6mm / 158.8° (near_right) | 未进圈 | 0.0% → 0.0% | 265.5mm / 93.9° | 107 | 0 | 0.0% |
