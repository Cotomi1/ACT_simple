# Panda Push-T · LeRobot ACT

Panda 用圆推杆将 T 形块推到目标位置和角度。ACT 每次重新规划读取俯视 RGB 和推杆实测 XY，预测下一段绝对目标 XY。训练、数据转换和评估统一使用 **50 Hz**、米制坐标和 LeRobot v2.1。

本项目为非商业课程作业，用于机器人仿真与模仿学习实验。

首次在训练电脑运行，请看 [PUSH T 如何训练](PUSH%20T如何训练的.md)。鼠标采集、回放检查和导出见 [如何采集数据](如何采集数据.md)。

## 目录

| 位置 | 内容 |
| --- | --- |
| `scripts/` | 数据转换、ACT 训练和推理、外部示范适配及 MuJoCo 再规划。 |
| `Panda-MuJoCo-PushT/` | MuJoCo 场景、网格、控制器、渲染器、鼠标采集脚本和默认评估所用的 `examples/` 样例。 |
| `data/new_recordings/` | 鼠标采集时自动创建，保存本机新录制的 HDF5。 |
| `data/self_collected/` | 历史自采 HDF5 归档，仅供复核。当前训练预设排除这些回合。 |
| `data/panda_mujoco/` | 3 条公开 Panda MuJoCo 测试示范，供重建训练集。 |
| `data/maniskill_processed/`、`data/isaac_lab_processed/` | 按来源存放 `replay/` 适配回放、`replan/` 本地再规划 HDF5 和验收日志。 |
| `data/yueduduo_isaac_original/` | 重新迁移 yueduduo 示范时按需下载的原始数据。ACT 训练直接读取 `data/training/` 下的 Parquet。 |
| `data/yueduduo_isaac_processed/` | 200 条本地再规划 HDF5，按 `part_*` 保存逐条复放结果。 |
| `data/training/` | 可直接用于 ACT 的 LeRobot 数据集。 |
| `outputs/` | 本机训练 checkpoint、评估视频和日志。 |

Panda 仿真运行文件来自上游固定提交，场景网格和许可随项目保留。[上游版本](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367) · [MIT 许可](Panda-MuJoCo-PushT/LICENSE) · [网格 Apache-2.0 许可](Panda-MuJoCo-PushT/assets/franka_emika_panda/LICENSE)

## 数据集来源

| 来源 | 原始数据 | 纳入训练的示范 |
| --- | --- | --- |
| 本项目鼠标遥操作 | 本项目成员在相同 MuJoCo 场景中采集的 HDF5 | 当前 0 条。旧版使用过 7 条、5,167 帧 |
| HarunSMetin 的 Panda MuJoCo Push-T | 上游公开的 3 条测试示范 [原始数据](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367/data/raw_smoke) | 3 条，134 帧 |
| ManiSkill 官方 PushT-v1 | 2,606 条，20 Hz，包含三种控制模式，Apache-2.0 [官方压缩包](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/main/demos/PushT-v1.zip) | 36 条轨迹适配，223 条基于源布局在本地再规划 |
| Hemoritris 的 Isaac Lab Franka Panda Push-T | 204 条键盘遥操作轨迹，68,154 帧，60 Hz [固定版本](https://github.com/Hemoritris/PushT-with-Franka-Panda/blob/99b4ce4e0a55e46f12a2acac5780e7857235f419/demonstrations/push_t_demos.npz) | 2 条轨迹适配，58 条基于源布局在本地再规划 |
| yueduduo 的 Isaac Lab Panda Push-T | 200 条，53,204 帧，25 Hz，MIT [ModelScope 数据](https://www.modelscope.cn/datasets/yueduduo/isaac_pusht) · [采集代码](https://github.com/yueduduo/isaac_pushT) | 200 条在本地重新采样起点并规划，127,623 帧 |

ACT 直接读取 `data/training/` 中已导出的 Parquet。重新导出训练集使用处理后的 HDF5。ManiSkill 原始 ZIP 的 SHA-256 为 `c2960e5d5dcc99d04fb4506b8a6bb8d8232b54f75e9f4fd0462189256f84e851`。

Isaac Lab 原始 NPZ 由上游发布，该固定版本未单独注明 NPZ 的再分发许可。仓库中的 60 条 Isaac Lab 来源示范是项目 MuJoCo 场景执行后记录的 HDF5、RGB 和动作，其中 2 条来自轨迹适配，58 条使用源布局再规划。重新迁移源示范时可从上游获取原件。[Isaac Lab 原始数据](https://github.com/Hemoritris/PushT-with-Franka-Panda/blob/99b4ce4e0a55e46f12a2acac5780e7857235f419/demonstrations/push_t_demos.npz)

| `data/training/` 下的目录 | 示范 / 帧 | 用途 |
| --- | ---: | --- |
| `baseline/` | 3 / 134 | 公开 Panda 对照组 |
| `maniskill_replay/` | 39 / 6,727 | 加入 36 条 ManiSkill 适配回放，也供再规划排除已入库种子 |
| `maniskill_expanded/` | 262 / 137,175 | ManiSkill 扩展对照组，含 223 条 ManiSkill 再规划示范 |
| `all_sources/` | **322 / 180,159** | 在 262 条对照组后追加 60 条 Hemoritris Isaac Lab 派生示范 |
| `all_sources_yueduduo/` | **522 / 307,782** | 默认训练集，在 `all_sources/` 后追加 200 条 yueduduo 派生示范 |

各训练集的 RGB 已嵌入 Parquet。`meta/source_episodes.json` 记录每条训练回合对应的 HDF5 路径、原始回合编号与适用的种子或版本。`generation_method: mujoco_push_replan` 标识本地再规划。

五套配方均已删除自采 episode，并重建连续的 episode／全局帧索引与元信息。历史 528／529 条结果对应旧数据，522 条训练效果待新实验验证。[失败复盘与大规模对照](Push-T-失败复盘与实验方案.md)

## 处理与验收

- 轨迹适配把源推杆或机械手路径对齐到本项目桌面，以本地控制器执行。ManiSkill 和 Isaac Lab 分别有 36 条和 2 条通过训练动作复放。
- 再规划使用源布局和合适的中间块体位姿。每次推动前，根据当前 T 块位姿试算接触点和短推动作。筛选时按 ManiSkill 种子去重，保持初始覆盖率至多 10%、块体距工作区边界至少 2 cm，必要时平移至多 3.5 cm。实际初始布局、筛选统计和回放结果可在 HDF5、`replan_selection.json` 及分批 `replays.jsonl` 中核查。
- 原训练集的 281 条再规划示范均在本地达到 **90% 目标覆盖率并保持 0.5 秒**，使用 50 Hz `float32` 训练动作复放也达标。该结果衡量示范能否复现。训练后的策略需在独立布局上评估。
- yueduduo 源回合对齐目标后的首帧覆盖率为 29.1%–41.0%，高于本项目初始化的 10% 上限。处理时每条保留源 T 块相对目标的初始角度，在本地重新采样 T 块位置和推头起点。在 165 条回合中，规划器还使用了源物块轨迹中的中间位姿。200 条各自重新生成并录制 50 Hz 动作和俯视 RGB，均通过同样的训练动作复放验收。处理方案和源回合编号记录在 `source_episodes.json`，尝试过程保存在 `part_*/replays.jsonl`。

## 采集和复现

采集脚本会启动鼠标操作窗口，并把新示范写入 `data/new_recordings/`。从 Conda 环境准备到按键、复放和导出，见 [如何采集数据](如何采集数据.md)。

### 重建共享数据

用公开 Panda、ManiSkill 和 Hemoritris 处理后的 HDF5 重建 322 条外部示范。`--preset shared` 可重建 262 条对照组。鼠标录制用于采集练习和单独复放。

```powershell
python "Push T/scripts/data.py" --preset all --output "Push T/data/training/all_sources_reexport"
```

### 重新迁移 Isaac Lab 源示范

需要试验新的轨迹适配时，先用 `--download` 从上游下载并校验 NPZ，再将结果写入新的目录。

```powershell
python "Push T/scripts/adapt_isaac_lab.py" --download
python "Push T/scripts/adapt_isaac_lab.py" --output "Push T/data/isaac_lab_processed/replay_trial"
python "Push T/scripts/repair_demos.py" --dataset isaac_lab --workers 8 --output "Push T/data/isaac_lab_processed/replan_trial"
```

需要重新适配 ManiSkill 时，把官方 ZIP 放在 `Push T/data/maniskill_original/PushT-v1.zip`，再运行 `python "Push T/scripts/adapt_maniskill.py" --inspect` 或 `python "Push T/scripts/repair_demos.py" --dataset maniskill --inspect`。回放和导出输出目录须为新目录。[ManiSkill 官方 ZIP](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/main/demos/PushT-v1.zip)

### 重建含 yueduduo 的训练集

仓库已提供通过复放的 HDF5 和扩展训练集。若只需从已有 HDF5 重新导出训练集，执行下面最后两条 PowerShell 命令即可。若要重新做源轨迹迁移，再运行前两条 Python 命令。下载固定版本 `5c8dd32f9841acc266121b6fb2d726940d0ebdf5` 约需 3.3 GB，脚本逐文件校验 SHA-256。导出沿用已有 322 条 Parquet，只渲染新加入的回合。重新运行时，给 `--output` 指定新目录。

```powershell
python "Push T/scripts/adapt_yueduduo.py" --download
python "Push T/scripts/adapt_yueduduo.py" --output "Push T/data/yueduduo_isaac_processed" --workers 6
$rawArgs = @(Get-ChildItem -Directory "Push T/data/yueduduo_isaac_processed/part_*" |
    Sort-Object Name | ForEach-Object { '--raw-dir'; $_.FullName })
python "Push T/scripts/data.py" --base-dataset "Push T/data/training/all_sources" --output "Push T/data/training/all_sources_yueduduo" @rawArgs
```

`scripts/map_pusht.py` 是 Diffusion Policy 原版二维 Zarr 的参考轨迹标定工具，供独立实验使用。上表的训练集来源不含该 Zarr。
