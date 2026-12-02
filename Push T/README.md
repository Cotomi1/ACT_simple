# Panda Push-T · LeRobot ACT

让 Panda 用圆推杆将 T 形块推到固定的目标位置和角度。采集和推理采用同一份公开 Panda + MuJoCo 场景、推杆控制器和高位相机。LeRobot 0.3.3 的 ACT 读取当前图像和实测推杆 XY，输出一段米制目标 XY。[公开场景与采集项目](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning)

第一次下载和训练请先读 [PUSH T 如何训练](PUSH%20T如何训练的.md)。本页说明数据来源、采集、回放与适配细节。

## 当前进度

- 采集、原始回放、LeRobot v2.1 转换、ACT 训练入口和 checkpoint 推理均已接通。当前本地保留 7 条自采成功示范，原始 HDF5 可以回放，正式 ACT 训练在训练设备进行。
- 推 T 的默认数据和策略频率为 **50 Hz**，与原始录制和底层控制器频率一致。早期 8 条示范的动作标签复测中，10 Hz、25 Hz 和 50 Hz 分别成功回放 3/8、5/8 和 8/8。这些结果衡量示范动作的复现程度。策略表现用留出的起始布局评估。
- Git 共享运行所需的 Panda 场景与采集代码、基线和混合训练集、可重新导出的 HDF5 和官方压缩包。新采集数据默认进入本地 `data/raw_local/`，训练输出保存在本地 `outputs/`。
- `environment.py` 恢复示范中保存的场景和相机。`data.py` 负责转换，`train.py` 启动 ACT 训练，`infer.py` 负责回放和策略评估。

| 文件或目录 | 用途 |
| --- | --- |
| `adapt_maniskill.py` | 把 ManiSkill 的关节状态恢复为推杆轨迹，在当前 MuJoCo 场景重新执行并记录通过验收的回合。 |
| `adapt_isaac_lab.py` | 下载固定版本的 Isaac Lab 示范，按本项目的 T 块形状和推杆接触位置转换轨迹，并在 MuJoCo 中验收。 |
| `map_pusht.py` | 读取 Diffusion Policy 原始 Zarr，按两组标定点把二维位置转换为桌面米制坐标，导出 `reference_*.npz` 和 `manifest.json` 供仿真回放。 |
| `Panda-MuJoCo-PushT/` | 运行所需的公开 MuJoCo 场景、机器人网格、采集脚本和 3 条测试示范。 |
| `data/maniskill/` | 完整 ManiSkill 官方压缩包和本机新生成的适配结果。 |
| `data/isaac_lab/` | 从上游下载的 Isaac Lab `.npz`、本地验收日志及通过验收的 HDF5。 |
| `data/recordings/` | 共享的 7 条自采 HDF5、36 条通过复验的 ManiSkill HDF5 和批量回放的验收日志。共享副本已移除 XML 中的录制机器网格路径。 |
| `data/panda_pusht_maniskill/` | 46 条示范的 50 Hz 混合训练集。 |
| `data/panda_pusht_with_isaac_lab/` | 加入 2 条 Isaac Lab 适配示范后本地生成的 48 条混合训练集。 |
| `data/raw_local/`、`data/panda_pusht/` | 分别存放本机新采集的 HDF5 与 10 条示范的训练基线。 |

## 数据集来源

| 来源 | 在项目中的用途 |
| --- | --- |
| HarunSMetin 的 Panda MuJoCo Push-T | 3 条公开的脚本测试示范，直接在同一套 MuJoCo 场景中渲染和转换。[原始数据](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367/data/raw_smoke) |
| 本项目的鼠标遥操作 | 7 条自行采集的 Panda MuJoCo 示范，原始 HDF5 位于 `data/recordings/raw_local/`。 |
| ManiSkill 官方 PushT-v1 | 原始压缩包包含 2,606 条示范。其中 36 条通过本项目 MuJoCo 复验，进入共享的 46 条混合训练集。[官方数据](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/main/demos/PushT-v1.zip) |
| Hemoritris 的 Isaac Lab Franka Panda Push-T | 原始文件包含 204 条键盘遥操作轨迹。其中 2 条通过本地 MuJoCo 复验，进入本地的 48 条混合训练集。[固定版本的数据文件](https://github.com/Hemoritris/PushT-with-Franka-Panda/blob/99b4ce4e0a55e46f12a2acac5780e7857235f419/demonstrations/push_t_demos.npz) |

## 下载共享训练数据

训练可直接使用 `Push T/data/panda_pusht_maniskill/` 的 **46 条示范、11,894 帧**。仓库同时提供 `Push T/data/panda_pusht/`，包含 **10 个回合、5,301 帧**，供对照。两个训练集均为 **50 Hz 的 LeRobot v2.1**。相机图像已嵌入 Parquet。`meta/source_episodes.json` 按导出顺序记录每个回合的来源目录、文件名和帧数。

| 来源 | 回合 | 帧数 |
| --- | ---: | ---: |
| 公开 Panda Push-T 的 `data/raw_smoke` 测试示范 | 3 | 134 |
| 本项目鼠标采集的 `data/raw_local` | 7 | 5,167 |

公开仓库提供三条脚本生成的测试示范。原项目用于训练策略的完整示范集未在公开仓库中发布。[公开示范](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367/data/raw_smoke)

安装 Git LFS 后，在仓库根目录运行：

```powershell
git lfs install
git lfs pull --include="Push T/**" --exclude=""
```

下载完成后，用 `train.py --dataset "Push T/data/panda_pusht_maniskill"` 训练 46 条混合示范。省略 `--dataset` 默认使用 10 条基线数据。

## 1. 在运行设备准备环境

以下命令在 **PowerShell** 中从本仓库根目录运行。推 T 需要 **Python 3.10、MuJoCo 3.14.0 和 LeRobot 0.3.3**。MuJoCo 版本需匹配 HDF5 所保存的仿真状态。为推 T 建独立环境，Lift 继续使用仓库根目录定义的 MuJoCo 3.3.7 环境。

```powershell
conda create -n act-pusht python=3.10 pip -y
conda activate act-pusht
python -m pip install -r "Push T/requirements.txt"
python -m pip check
python -c "import mujoco, torch; print('MuJoCo', mujoco.__version__, 'CUDA', torch.cuda.is_available())"
```

依赖清单使用仓库已验证的 PyTorch 2.7.1 与 CUDA 12.8 构建，CPU 短训也可使用这套安装。正式 GPU 训练需要兼容的 NVIDIA 显卡和驱动，数据转换、视频与评估需要可用的离屏渲染。首次使用默认 ResNet-18 权重需联网或已有缓存。

项目已携带公开 Panda MuJoCo 项目提交 `efad682df6e53497c9adfb32488ba8c4f3bc8367` 的运行文件与测试示范。原始许可随目录保留。[上游版本](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367) · [MIT 许可](Panda-MuJoCo-PushT/LICENSE) · [机器人网格的 Apache-2.0 许可](Panda-MuJoCo-PushT/assets/franka_emika_panda/LICENSE)

在每个用于以下步骤的 PowerShell 窗口中设定路径：

```powershell
$pushtSource = (Resolve-Path 'Push T/Panda-MuJoCo-PushT').Path
$pushtExample = Join-Path $pushtSource 'data/raw_smoke/episode_000000.hdf5'
$pushtRaw = Join-Path $PWD.Path 'Push T/data/raw_local'
```

## 2. 采集与回放

本机的轻量 `pusht-collect` 环境可以继续用于鼠标采集和示范回放。首次单独配置轻量环境时可只装 MuJoCo 3.14.0、Shapely、NumPy、h5py、PyYAML、pygame 和 OpenCV，其版本见 [依赖清单](requirements.txt)。

```powershell
$env:MUJOCO_GL = 'glfw'
$env:PYOPENGL_PLATFORM = 'win32'
python -X utf8 (Join-Path $pushtSource 'scripts/02_collect.py') --raw-dir $pushtRaw
```

按住鼠标左键移动推杆，首次按下开始录制。覆盖率达到 **90% 并保持 0.5 秒**后自动保存为 HDF5。按 `R` 换布局，按 `Q` 退出。正式示范应包含不同起始位置、角度与接触点，并覆盖两个方向的转动。

下面用公开样例验证环境，也可把 `$pushtExample` 换成一条实际采集的 HDF5。覆盖率是实际 T 与目标 T 的相交面积除以目标面积。

```powershell
python "Push T/infer.py" --source $pushtSource --episode $pushtExample --replay --video "Push T/outputs/replay_000000.mp4"
python "Push T/infer.py" --source $pushtSource --episode $pushtExample --replay-actions
```

- `--replay` 从初始状态执行鼠标录制的命令，用于核对回放视频和推杆误差。
- `--replay-actions` 从同一初始状态执行数据转换所用的动作标签，用于核对训练标签的成功状态、峰值和最终覆盖率。可以加 `--fps 25` 或 `--fps 10` 做对照，导出同频率的数据时使用同样的 `--fps`。

## 3. 导出 50 Hz LeRobot 数据

先用公开的三条示范跑一次导出。它们是测试样例，适合检查接口。

```powershell
conda activate act-pusht
python "Push T/data.py" --source $pushtSource --output "Push T/data/panda_pusht_smoke"
```

导出只选成功且未标记丢弃的 HDF5。每个文件写成一个 LeRobot episode。默认恢复每个 50 Hz 控制步的执行前状态，再拍摄画面并配上同一时刻即将执行的动作。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `observation.images.overhead` | `96 × 96 × 3` | 高位相机的 RGB 图像 |
| `observation.state` | `(2,)` | 当前实测推杆位置 `tip_xy[t]`，单位为米 |
| `action` | `(2,)` | 即将执行的绝对目标 `action_xy[t]`，单位为米 |

公开样例应得到 **3 个回合、134 帧**。检查 `meta/info.json` 的 `codebase_version` 为 `v2.1` 且 `fps` 为 50。`meta/source_episodes.json` 记录来源文件和每回合帧数。旧的 10 Hz 数据应从原始 HDF5 重新导出到新目录，以恢复中间控制步和对应的相机图像。每次导出使用一个新输出目录。

要复现或扩充混合数据集，把自采的完整回合复制到训练设备的 `Push T/data/raw_local`。重复传入 `--raw-dir` 可按参数顺序合并多个来源。留出的回合或初始布局用于评估。共享的 10 条适合验收训练链路，正式训练需补充示范。重新导出的数据用 `--dataset` 指定后再训练。

```powershell
$pushtPublic = Join-Path $pushtSource 'data/raw_smoke'
python "Push T/data.py" --source $pushtSource --raw-dir $pushtPublic --raw-dir $pushtRaw --output "Push T/data/panda_pusht_reexport"
```

## 4. 短训、正式训练与评估

在训练设备上先用公开样例做 20 次优化器更新，检查损失数值和 checkpoint 写入。

```powershell
python "Push T/train.py" --dataset "Push T/data/panda_pusht_smoke" --output "Push T/outputs/act_smoke" --device cpu --steps 20 --batch-size 2 --chunk-size 20 --action-steps 5 --no-pretrained-backbone
```

正式训练可从 10,000 步、批量大小 8 起步，按显存和结果调整。训练器读取数据集的频率，默认预测约 **2 秒**的目标，执行约 **0.5 秒**后再看图重新预测。50 Hz 时分别对应 **100 步和 25 步**。上面的短训参数用较短的动作块，便于快速检查代码和数据。

```powershell
python "Push T/train.py" --dataset "Push T/data/panda_pusht" --output "Push T/outputs/act_pusht" --device cuda --steps 10000 --batch-size 8
```

用训练生成的整个 `pretrained_model` 目录进行评估。推理读取其中的 `pusht.json` 选择频率。50 Hz 时，每 0.02 秒执行一个 ACT 目标，推进一个底层控制步。较旧的 checkpoint 若缺少频率文件，可用 `--fps 10` 指定原训练频率。

```powershell
python "Push T/infer.py" --source $pushtSource --episode $pushtExample --checkpoint "Push T/outputs/act_pusht/checkpoints/010000/pretrained_model" --seed 42 --video "Push T/outputs/act_seed42.mp4"
```

`--episode` 提供示范中保存的场景和相机设置。`--seed` 决定此次策略评估的起始布局。默认上限为 40 秒的仿真时间。短训 checkpoint 路径为 `Push T/outputs/act_smoke/checkpoints/000020/pretrained_model`。正式评估时，固定一组未用于训练的起始布局，记录成功回合数、总回合数、峰值覆盖率和最终覆盖率。

## 5. 用 ManiSkill 官方示范扩充数据

通过 Git LFS 下载的完整 `PushT-v1.zip` 放在 `data/maniskill/`。该压缩包共 35,715,188 字节，SHA-256 为 `c2960e5d5dcc99d04fb4506b8a6bb8d8232b54f75e9f4fd0462189256f84e851`。内含三组以不同控制模式录制的成功示范，分别是末端位置增量 **888 条**、末端位姿增量 **719 条**、关节位置增量 **999 条**。各组有重复的初始种子，建议先选一组试跑。源数据由 ManiSkill 项目发布，许可为 Apache-2.0。[数据集和许可](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations) · [官方压缩包](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/main/demos/PushT-v1.zip) · [Apache-2.0 文本](Panda-MuJoCo-PushT/assets/franka_emika_panda/LICENSE)

### 适配和验收

1. 输入是 ZIP 中的官方回合索引和 HDF5。适配脚本从每帧 Panda 关节位置计算推杆末端 XY。原始三种动作接口都可通过这条路径转换。
2. 对齐目标 T 的质心和角度，再按 T 块横梁长度从 20 cm 缩放到 16 cm。原始推杆轨迹为 20 Hz。脚本按本地控制器的工作空间和速度上限生成 50 Hz 的目标 XY，在 MuJoCo 中重新执行。
3. 原始回放和训练标签复放均需达到 **90% 覆盖率并保持 0.5 秒**。第二次从相同初始状态出发，执行 LeRobot 实际保存的 `float32` 米制目标。两次都通过的回合保存为项目原生 HDF5。导出时由 MuJoCo 重新渲染俯视图。每次回放的源回合编号、种子、峰值和最终覆盖率记录在 `replays.jsonl`。[ManiSkill 场景定义](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/push_t.py) · [Panda 推杆模型](https://github.com/haosulab/ManiSkill/blob/802cb20bc72fffc07096934554830d6ec28fa6a8/mani_skill/assets/robots/panda/panda_stick.urdf)

在 `pusht-collect` 或 `act-pusht` 环境运行以下命令，查看压缩包内容并试跑前 12 条末端位置示范。下载到其他设备时，将官方 ZIP 保存到 `Push T/data/maniskill/PushT-v1.zip`，可用 `Get-FileHash -Algorithm SHA256` 核对文件。

```powershell
python "Push T/adapt_maniskill.py" --inspect
python "Push T/adapt_maniskill.py" --limit 12 --output "Push T/data/maniskill/replays_trial"
```

将 `--limit 12` 省略即可处理所选模式的完整回合列表。`--mode` 默认为 `pd_ee_delta_pos`，另支持 `pd_ee_delta_pose` 和 `pd_joint_delta_pos`。`--start` 指定从官方列表的位置开始，适合分批执行。每次运行使用新的输出目录。

### 本次完整回放结果

| 官方控制模式 | 尝试回合 | MuJoCo 初次达标 | 动作标签复放达标 | 导出帧数 |
| --- | ---: | ---: | ---: | ---: |
| `pd_ee_delta_pos` | 888 | 32 | 31 | 5,919 |
| `pd_ee_delta_pose` | 719 | 6 | 3 | 485 |
| `pd_joint_delta_pos` | 999 | 2 | 2 | 189 |
| 合计 | 2,606 | 40 | 36 | 6,593 |

本次通过 36 条，源种子各不相同。轨迹经过几何对齐后，推杆在两个仿真器中仍会受到不同的接触和控制动态影响。通过数约占原始示范的 1.4%。通过数最多的 `pd_ee_delta_pos` 回合初始覆盖率中位数为 28.8%，7 条自采示范为 3.0%。评估混合数据训练出的策略时，使用独立采样的项目起始布局。共享的批量回放日志在 `data/recordings/maniskill/replays_*/part_*/replays.jsonl`。末端位置模式最初在加入动作复验前运行，补做的检查见该模式目录中的 `action_audit.jsonl`。

### 使用混合训练集

混合数据为 `Push T/data/panda_pusht_maniskill/`，共 **46 个回合、11,894 帧，50 Hz，LeRobot v2.1**，约 170 MB。其中 3 条来自公开 Panda MuJoCo 测试示范，7 条是自行采集的示范，36 条来自 ManiSkill。已逐帧核对时间戳、末端位置和动作标签，对五组来源各抽一帧重渲染核对 RGB，并用 ACT 数据加载器读出了 100 步动作块。

在训练设备拉取本仓库的 Push T LFS 文件后，从仓库根目录运行下面的命令。默认动作块为 100 步，每次预测后执行前 25 步。

```powershell
conda activate act-pusht
python "Push T/train.py" --dataset "Push T/data/panda_pusht_maniskill" --output "Push T/outputs/act_maniskill" --device cuda --steps 10000 --batch-size 8
```

如需重新导出，在 `act-pusht` 环境里将每个合格回放目录各传一次 `--raw-dir`，并传入原有公开测试示范和自采 HDF5。以下命令以一个回放目录为例，`$pushtPublic`、`$pushtRaw` 按前文设置。完整导出的 `meta/source_episodes.json` 还记录每条 ManiSkill 示范的控制模式、源回合编号与种子。

```powershell
python "Push T/data.py" --source $pushtSource --raw-dir $pushtPublic --raw-dir $pushtRaw --raw-dir "Push T/data/maniskill/replays_trial" --output "Push T/data/panda_pusht_maniskill_trial"
```

## 6. 加入 Isaac Lab Panda Push-T

源文件 `demonstrations/push_t_demos.npz` 有 **204 条轨迹、68,154 帧**。遥操作仿真按 `1/120` 秒的物理步长、每两个物理步记录一次，控制频率为 **60 Hz**。每帧记录 T 块位置和姿态、Panda 机械手实测 XY 和下一步目标 XY。采集脚本允许保存未完成的回合。上游固定版本没有给示范文件标注再分发许可。GitHub 提供适配代码和复现命令，原始数据直接从发布者处下载，回放及派生训练集在本地生成。[上游仓库](https://github.com/Hemoritris/PushT-with-Franka-Panda/tree/99b4ce4e0a55e46f12a2acac5780e7857235f419)

脚本以源示范中最后一个接近源目标的 T 块位姿为参照，对齐本项目的目标姿态。它使用实测机械手路径，在接触附近按 T 块轮廓修正了短茎与长茎、原机械手与圆推杆之间的差异。控制指令在现有 MuJoCo 控制器中以 **50 Hz** 执行，首次回放和训练标签复放都要达到 **90% 覆盖率并保持 0.5 秒**。通过后的图像和动作取自本项目 MuJoCo 回放，`source_episodes.json` 保留源轨迹编号与提交版本。

本次检查了全部 204 条，203 条具备接近源目标的记录并执行了回放。5 条首次达标，2 条的训练标签复放也通过，源轨迹编号为 **15 和 73**（从 0 开始）。它们新增 **703 帧**，合并后为 **48 条、12,597 帧，50 Hz 的 LeRobot v2.1**。低通过率反映当前轨迹映射在两套场景中的复现程度。

从仓库根目录，在 `pusht-collect` 或 `act-pusht` 环境下载并回放。下载会核对文件 SHA-256，逐条验收结果保存在 `data/isaac_lab/replays/replays.jsonl`。

```powershell
python "Push T/adapt_isaac_lab.py" --download
python "Push T/adapt_isaac_lab.py" --inspect
python "Push T/adapt_isaac_lab.py" --output "Push T/data/isaac_lab/replays"
```

切换到 `act-pusht`，拉取共享的 Push T 文件后，将通过验收的 Isaac Lab 回放与原有 46 条示范重新导出到新目录。

```powershell
conda activate act-pusht
$pushtSource = 'Push T/Panda-MuJoCo-PushT'
$pushtRawArgs = @('--raw-dir', "$pushtSource/data/raw_smoke", '--raw-dir', 'Push T/data/recordings/raw_local')
foreach ($run in Get-ChildItem 'Push T/data/recordings/maniskill' -Directory | Sort-Object Name) {
    foreach ($part in Get-ChildItem -LiteralPath $run.FullName -Directory | Sort-Object Name) {
        $pushtRawArgs += @('--raw-dir', $part.FullName)
    }
}
$pushtRawArgs += @('--raw-dir', 'Push T/data/isaac_lab/replays')
python "Push T/data.py" --source $pushtSource @pushtRawArgs --output "Push T/data/panda_pusht_with_isaac_lab"
python "Push T/train.py" --dataset "Push T/data/panda_pusht_with_isaac_lab" --output "Push T/outputs/act_with_isaac_lab" --device cuda --steps 10000 --batch-size 8
```

## 7. 其他二维示范

`map_pusht.py` 是 Diffusion Policy 原版二维示范的坐标标定工具。它读取解压后的 Zarr、拆分回合，并根据标定点和轴方向，将二维推头目标、实测推头和 T 块位置转换为 Panda 桌面的米制参考坐标。导出的 `.npz` 供后续仿真回放使用。

```powershell
python -m pip install "zarr>=2.18,<3"
python "Push T/map_pusht.py" "<解压后的 .zarr 目录>" --source sim --inspect
```
