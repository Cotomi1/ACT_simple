# Deep Trace Diagnosis: `blind_4201_4250_round4_s70000_exec60_hard`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_4201_4250_round4_c90_kl2_nopause_s70000_exec60_hard`
- **总体成绩**: **38/50 (76.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `15/22 (68.2%)` vs 小角度差 (`< 90°`): `23/28 (82.1%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `34.09°` vs 失败局 `38.81°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `80.68` 帧 vs 失败局 `216.67` 帧
- **接触后换块跳变 P95 均值**: 成功局 `21.01 mm` vs 失败局 `28.39 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `near_goal_coupled_pose_residual` | 3 | `4206, 4216, 4246` |
| `failed_outer_yaw_alignment` | 3 | `4238, 4240, 4241` |
| `mid_push_stalled_far_from_goal` | 2 | `4214, 4243` |
| `policy_stalled_hesitation` | 2 | `4221, 4242` |
| `overshoot_pushed_off_goal` | 1 | `4226` |
| `goal_reached_insufficient_hold_time` | 1 | `4250` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 4206 | `near_goal_coupled_pose_residual` | 131.8mm / 80.0° (near_left) | 65.4° | 89.58% → 89.58% | 6.0mm / 1.8° | 129 | 146 | 55.07% |
| 4214 | `mid_push_stalled_far_from_goal` | 98.8mm / 162.9° (near_right) | 129.3° | 33.39% → 33.39% | 58.5mm / 3.4° | 62 | 15 | 17.38% |
| 4216 | `near_goal_coupled_pose_residual` | 139.3mm / 67.5° (near_left) | 4.0° | 83.17% → 0.0% | 300.5mm / 155.0° | 201 | 26 | 83.17% |
| 4221 | `policy_stalled_hesitation` | 121.0mm / 101.3° (near_right) | 11.0° | 86.29% → 86.29% | 7.0mm / 0.0° | 110 | 758 | 20.64% |
| 4226 | `overshoot_pushed_off_goal` | 142.8mm / 38.0° (near_left) | 13.2° | 91.02% → 41.29% | 36.8mm / 4.1° | 238 | 104 | 91.02% |
| 4238 | `failed_outer_yaw_alignment` | 145.4mm / 160.5° (near_right) | 未进圈 | 0.0% → 0.0% | 271.5mm / 100.2° | 99 | 0 | 0.0% |
| 4240 | `failed_outer_yaw_alignment` | 89.5mm / 153.2° (far_left) | 未进圈 | 8.35% → 0.0% | 312.3mm / 117.7° | 91 | 0 | 8.35% |
| 4241 | `failed_outer_yaw_alignment` | 109.5mm / 159.9° (far_left) | 未进圈 | 18.8% → 0.0% | 273.7mm / 61.4° | 68 | 0 | 18.8% |
| 4242 | `policy_stalled_hesitation` | 154.5mm / 139.5° (far_left) | 35.1° | 89.31% → 89.31% | 5.3mm / 0.9° | 111 | 1091 | 47.83% |
| 4243 | `mid_push_stalled_far_from_goal` | 119.2mm / 3.6° (near_right) | 4.1° | 34.54% → 34.54% | 51.5mm / 4.1° | 28 | 107 | 0.0% |
| 4246 | `near_goal_coupled_pose_residual` | 120.7mm / 111.8° (far_left) | 73.5° | 87.82% → 83.41% | 7.1mm / 4.4° | 140 | 22 | 32.37% |
| 4250 | `goal_reached_insufficient_hold_time` | 142.8mm / 27.3° (far_right) | 13.7° | 93.15% → 89.93% | 5.5mm / 0.5° | 116 | 331 | 29.03% |
