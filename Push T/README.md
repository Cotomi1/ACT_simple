# Panda Push-T · LeRobot ACT

让 Panda 用圆推杆将 T 形块推到固定的目标位置和角度。采集和推理采用同一份公开 Panda + MuJoCo 场景、推杆控制器和高位相机。LeRobot 0.3.3 的 ACT 读取当前图像和实测推杆 XY，输出一段米制目标 XY。[公开场景与采集项目](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning)

## 当前进度

- 采集、原始回放、LeRobot v2.1 转换、ACT 训练入口和 checkpoint 推理均已接通。当前本地保留 7 条自采成功示范，原始 HDF5 可以回放，正式 ACT 训练在训练设备进行。
- 推 T 的默认数据和策略频率为 **50 Hz**，与原始录制和底层控制器频率一致。早期 8 条示范的动作标签复测中，10 Hz、25 Hz 和 50 Hz 分别成功回放 3/8、5/8 和 8/8。这些结果衡量示范动作的复现程度。策略表现用留出的起始布局评估。
- `Panda-MuJoCo-PushT/` 是第三方场景和采集代码。Git 共享 `data/panda_pusht/` 中的训练表和元信息，原始录制、训练输出和该源码目录由 Git 忽略。场景和完整状态回放所需的 HDF5 按本页准备。
- `environment.py` 恢复示范中保存的场景和相机。`data.py` 负责转换，`train.py` 启动 ACT 训练，`infer.py` 负责回放和策略评估。仓库根目录的 `map_pusht.py` 用于原版二维 Zarr 轨迹的坐标映射。

## 下载共享训练数据

仓库提供 `Push T/data/panda_pusht/`，包含 **10 个回合、5,301 帧**，格式为 **50 Hz 的 LeRobot v2.1**。相机图像已嵌入 Parquet。`meta/source_episodes.json` 按导出顺序记录每个回合的来源目录、文件名和帧数。

| 来源 | 回合 | 帧数 |
| --- | ---: | ---: |
| 公开 Panda Push-T 的 `data/raw_smoke` 测试示范 | 3 | 134 |
| 本项目鼠标采集的 `data/raw_local` | 7 | 5,167 |

公开仓库提供三条脚本生成的测试示范。原项目用于训练策略的完整示范集未在公开仓库中发布。[公开示范](https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning/tree/efad682df6e53497c9adfb32488ba8c4f3bc8367/data/raw_smoke)

安装 Git LFS 后，在仓库根目录运行：

```powershell
git lfs install
git lfs pull --include="Push T/data/panda_pusht/**"
```

下载完成后，`train.py` 使用此目录作为默认数据集。训练设备可以直接使用共享数据，回放、重新渲染和评估时再准备下文中的场景代码。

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

首次在其他设备准备公开源码时，运行：

```powershell
git clone https://github.com/HarunSMetin/PushT-Franka-Panda-imitation-learning.git "Push T/Panda-MuJoCo-PushT"
git -C "Push T/Panda-MuJoCo-PushT" checkout --detach efad682df6e53497c9adfb32488ba8c4f3bc8367
```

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
