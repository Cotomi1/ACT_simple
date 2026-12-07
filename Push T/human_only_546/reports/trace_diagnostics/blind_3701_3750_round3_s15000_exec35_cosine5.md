# Deep Trace Diagnosis: `blind_3701_3750_round3_s15000_exec35_cosine5`

- **评估目录**: `D:\MachineL_PJ_Env\pusht_human_only\outputs\blind_3701_3750_round3_ft70k_lr3e6_kl2_nopause_s15000_exec35_cosine5`
- **总体成绩**: **45/50 (90.0%)**
- **初始大角度差 (`|Δyaw| ≥ 90°`) 成功率**: `26/30 (86.7%)` vs 小角度差 (`< 90°`): `19/20 (95.0%)`
- **进入目标 60 mm 圈内时的平均角度残差**: 成功局 `25.93°` vs 失败局 `80.5°`
- **中途策略停滞 (`≥0.3s` 帧均值)**: 成功局 `38.67` 帧 vs 失败局 `115.4` 帧
- **接触后换块跳变 P95 均值**: 成功局 `10.01 mm` vs 失败局 `16.99 mm`

## 1. 失败局细粒度物理机制拆解

| 失败物理子类型 | 局数 | 对应种子 |
| :--- | ---: | :--- |
| `policy_stalled_hesitation` | 2 | `3717, 3731` |
| `failed_outer_yaw_alignment` | 1 | `3719` |
| `pushed_away_after_partial_align` | 1 | `3739` |
| `mid_push_stalled_far_from_goal` | 1 | `3740` |

## 2. 逐失败种子几何与运动学明细

| Seed | 子类型 | 初始距离/角度差 | 60mm圈角度差 | 峰值/最终覆盖 | 最终位置/角度残差 | 接触段数 | 停滞帧 | 最大回撤 |
| ---: | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: |
| 3717 | `policy_stalled_hesitation` | 138.5mm / 113.8° (far_right) | 79.1° | 64.16% → 28.56% | 63.3mm / 116.9° | 128 | 285 | 44.82% |
| 3719 | `failed_outer_yaw_alignment` | 156.8mm / 108.4° (far_left) | 未进圈 | 6.29% → 0.0% | 284.4mm / 58.8° | 43 | 0 | 6.29% |
| 3731 | `policy_stalled_hesitation` | 136.5mm / 72.8° (far_right) | 未进圈 | 32.33% → 15.3% | 71.8mm / 16.4° | 34 | 187 | 17.04% |
| 3739 | `pushed_away_after_partial_align` | 123.9mm / 96.3° (near_left) | 81.9° | 43.8% → 0.0% | 175.2mm / 19.3° | 32 | 0 | 43.8% |
| 3740 | `mid_push_stalled_far_from_goal` | 125.4mm / 96.6° (near_right) | 未进圈 | 1.72% → 0.0% | 314.1mm / 10.5° | 61 | 105 | 1.72% |
