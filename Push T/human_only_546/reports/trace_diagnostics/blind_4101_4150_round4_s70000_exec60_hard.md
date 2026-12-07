# Deep Trace Diagnosis: `blind_4101_4150_round4_s70000_exec60_hard`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_4101_4150_round4_c90_kl2_nopause_s70000_exec60_hard`
- **总体成绩**: **41/50 (82.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `18/22 (81.8%)` vs 小角度差 (`< 90°`): `23/28 (82.1%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `22.89°` vs 失败局 `59.64°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `49.8` 帧 vs 失败局 `90.56` 帧
- **接触后换块跳变 P95 均值**: 成功局 `20.75 mm` vs 失败局 `39.34 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `pushed_away_after_partial_align` | 4 | `4108, 4128, 4143, 4148` |
| `failed_outer_yaw_alignment` | 2 | `4125, 4137` |
| `mid_push_stalled_far_from_goal` | 1 | `4106` |
| `near_goal_coupled_pose_residual` | 1 | `4109` |
| `policy_stalled_hesitation` | 1 | `4122` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 4106 | `mid_push_stalled_far_from_goal` | 173.4mm / 42.7° (far_left) | 未进圈 | 5.89% → 0.0% | 334.2mm / 7.5° | 59 | 0 | 5.89% |
| 4108 | `pushed_away_after_partial_align` | 171.2mm / 45.7° (near_left) | 1.3° | 62.35% → 0.0% | 256.4mm / 69.2° | 104 | 0 | 62.35% |
| 4109 | `near_goal_coupled_pose_residual` | 159.8mm / 38.0° (near_left) | 10.3° | 71.9% → 0.0% | 347.7mm / 98.7° | 134 | 0 | 71.9% |
| 4122 | `policy_stalled_hesitation` | 157.0mm / 50.1° (far_right) | 18.3° | 88.4% → 88.4% | 5.1mm / 2.4° | 75 | 796 | 14.74% |
| 4125 | `failed_outer_yaw_alignment` | 124.2mm / 172.8° (far_right) | 未进圈 | 0.25% → 0.0% | 393.9mm / 147.6° | 36 | 0 | 0.25% |
| 4128 | `pushed_away_after_partial_align` | 172.0mm / 101.5° (far_right) | 95.2° | 41.7% → 0.0% | 311.7mm / 20.2° | 97 | 0 | 41.7% |
| 4137 | `failed_outer_yaw_alignment` | 156.1mm / 21.0° (far_right) | 未进圈 | 5.04% → 0.0% | 321.7mm / 55.9° | 24 | 0 | 5.04% |
| 4143 | `pushed_away_after_partial_align` | 118.9mm / 157.2° (far_right) | 173.1° | 64.73% → 0.0% | 292.6mm / 62.7° | 197 | 0 | 64.73% |
| 4148 | `pushed_away_after_partial_align` | 88.6mm / 167.9° (far_left) | 未进圈 | 32.15% → 32.15% | 68.1mm / 4.9° | 79 | 19 | 22.45% |
