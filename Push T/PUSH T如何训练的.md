# PUSH T 如何训练

在训练设备上克隆项目，下载 **529 条、312,949 帧、50 Hz** 的扩展训练集。从克隆仓库的根目录执行以下命令。正式训练用 NVIDIA GPU，本地也可用 CPU 验证流程。

## 1. 下载项目和训练集

安装 Git LFS 后，在 PowerShell 运行：

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Cotomi1/ACT_simple.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location ACT_simple
git lfs pull --include="Push T/data/training/all_sources_yueduduo/**,Push T/Panda-MuJoCo-PushT/examples/**" --exclude=""
```

已有项目的电脑用 `git pull --ff-only` 更新，再执行最后一行。Linux 可用 `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Cotomi1/ACT_simple.git`，然后 `cd ACT_simple`，执行相同的下载命令。

首次只需下载训练表、评估示范和 Git 自带的仿真文件。需要对照组和处理后的 HDF5 时，用 `git lfs pull --include="Push T/**" --exclude=""`。如果 Git LFS 长时间没有传输进度，可以停下来，在配好下一节的 Python 环境后改用：

```powershell
python "Push T/scripts/download_shared.py"
```

该备用入口逐个校验文件并跳过已有文件。加 `--all` 可下载全部共享 Push T 数据。

## 2. 配置训练环境

```powershell
conda create -n act-pusht python=3.10 pip -y
conda activate act-pusht
python -m pip install -r "Push T/requirements.txt"
python -m pip check
python -c "import mujoco, torch; print('MuJoCo', mujoco.__version__, 'PyTorch', torch.__version__, 'CUDA', torch.cuda.is_available())"
```

应看到 MuJoCo **3.14.0**。正式训练前确认 `CUDA True`。这套环境使用 LeRobot 0.3.3 和 PyTorch 2.7.1 的 CUDA 12.8 构建。

## 3. 检查数据并训练

下面使用 529 条扩展集。如果要复现原来的 329 条实验，先下载 `all_sources/` 的 Git LFS 文件，再把 `$trainData` 改为 `Push T/data/training/all_sources`。[重建扩展训练集](README.md#重建含-yueduduo-的训练集)

```powershell
$trainData = 'Push T/data/training/all_sources_yueduduo'
python -c "import json; from pathlib import Path; p=Path(r'$trainData'); m=json.loads((p/'meta/info.json').read_text()); print(m['codebase_version'],m['fps'],m['total_episodes'],m['total_frames']); assert len(list(p.glob('data/**/*.parquet')))==m['total_episodes']; assert (p/'data/chunk-000/episode_000000.parquet').open('rb').read(4)==b'PAR1', 'Run git lfs pull'"
```

329 条训练集应输出 `v2.1 50 329 185326`，529 条扩展集应输出 `v2.1 50 529 312949`。仓库也提供 269 条的 ManiSkill 对照集 `data/training/maniskill_expanded/` 和 10 条的基线 `data/training/baseline/`。[数据来源和复现步骤](README.md#数据集来源)

先做 20 步 CPU 短训，检查损失是否为有限数值，以及 checkpoint 是否成功保存。短训跳过预训练视觉权重。

```powershell
python "Push T/scripts/train.py" --dataset $trainData --output "Push T/outputs/act_smoke" --device cpu --steps 20 --batch-size 2 --chunk-size 20 --action-steps 5 --no-pretrained-backbone
```

短训 checkpoint 位于 `Push T/outputs/act_smoke/checkpoints/000020/pretrained_model/`。正式训练可从 10,000 步开始，显存不足时调小 `--batch-size`。默认每次预测 100 个目标并执行前 25 个，对应 2 秒的动作块与 0.5 秒的重新规划间隔。首次加载 ResNet-18 权重需联网或已有缓存。

```powershell
python "Push T/scripts/train.py" --dataset $trainData --output "Push T/outputs/act_shared" --device cuda --steps 10000 --batch-size 8
```

## 4. 评估 checkpoint

先用随仿真提供的公开示范检查仿真。默认样例位于 `Panda-MuJoCo-PushT/examples/`，命令应打印 `Success: True`。

```powershell
python "Push T/scripts/infer.py" --replay-actions
```

训练完成后，用新的随机起始布局评估。Windows 自动使用 GLFW 离屏渲染，Linux 默认使用 EGL。

```powershell
$ckpt = 'Push T/outputs/act_shared/checkpoints/010000/pretrained_model'
python "Push T/scripts/infer.py" --checkpoint $ckpt --seed 1001 --video "Push T/outputs/act_seed1001.mp4"
```

成功要求覆盖目标至少 **90% 并持续 0.5 秒**。固定一组没用于训练的种子，例如 `1001` 到 `1010`，对每个 checkpoint 用同一组种子测一次，报告成功回合数、总回合数和成功率。更换训练或视频输出时请指定新路径。
