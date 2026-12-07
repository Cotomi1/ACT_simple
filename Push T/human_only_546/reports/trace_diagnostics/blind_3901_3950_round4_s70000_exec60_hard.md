# Deep Trace Diagnosis: `blind_3901_3950_round4_s70000_exec60_hard`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_3901_3950_round4_c90_kl2_nopause_s70000_exec60_hard`
- **总体成绩**: **43/50 (86.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `22/23 (95.7%)` vs 小角度差 (`< 90°`): `21/27 (77.8%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `37.46°` vs 失败局 `34.8°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `59.05` 帧 vs 失败局 `242.57` 帧
- **接触后换块跳变 P95 均值**: 成功局 `20.06 mm` vs 失败局 `28.32 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `policy_stalled_hesitation` | 2 | `3915, 3921` |
| `goal_reached_insufficient_hold_time` | 1 | `3905` |
| `overshoot_pushed_off_goal` | 1 | `3909` |
| `failed_outer_yaw_alignment` | 1 | `3923` |
| `pushed_away_after_partial_align` | 1 | `3926` |
| `mid_push_stalled_far_from_goal` | 1 | `3930` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 3905 | `goal_reached_insufficient_hold_time` | 135.3mm / 15.2° (far_left) | 91.7° | 91.27% → 91.27% | 4.2mm / 0.8° | 277 | 17 | 38.72% |
| 3909 | `overshoot_pushed_off_goal` | 87.1mm / 154.4° (near_right) | 2.8° | 89.74% → 29.04% | 70.2mm / 2.2° | 142 | 173 | 60.72% |
| 3915 | `policy_stalled_hesitation` | 125.1mm / 1.8° (far_left) | 2.8° | 89.39% → 89.39% | 5.2mm / 0.7° | 32 | 1068 | 0.0% |
| 3921 | `policy_stalled_hesitation` | 151.9mm / 11.8° (far_right) | 6.9° | 89.42% → 89.42% | 6.5mm / 3.7° | 38 | 424 | 0.15% |
| 3923 | `failed_outer_yaw_alignment` | 166.6mm / 19.2° (far_right) | 未进圈 | 3.99% → 0.0% | 306.8mm / 46.8° | 65 | 0 | 3.99% |
| 3926 | `pushed_away_after_partial_align` | 121.4mm / 66.0° (far_right) | 102.4° | 42.7% → 0.0% | 281.7mm / 34.0° | 57 | 0 | 42.7% |
| 3930 | `mid_push_stalled_far_from_goal` | 102.4mm / 17.3° (far_right) | 2.2° | 34.08% → 34.08% | 57.7mm / 3.6° | 49 | 16 | 0.0% |
