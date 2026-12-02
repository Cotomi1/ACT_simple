# PUSH T 如何训练

这个项目用 ACT 学习在 MuJoCo 中控制 Panda 推杆。每一帧输入是俯视 RGB 和当前推杆的 `(x, y)` 实测位置，训练标签是下一控制步要执行的 `(x, y)` 目标，坐标单位为米。数据频率为 50 Hz，每 0.02 秒对应一个控制步。

主流程直接使用仓库内的训练集。命令以 Windows PowerShell 为例，从仓库根目录运行。正式训练建议在有 NVIDIA GPU 的训练设备上进行。

## 1. 克隆项目并下载数据

先安装 Git LFS，再运行以下命令。克隆时暂缓下载大文件，随后只下载 Push T 目录的 LFS 文件。

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Cotomi1/ACT_simple.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location ACT_simple
git lfs pull --include="Push T/**" --exclude=""
```

已有克隆可从仓库根目录运行 `git pull --ff-only`，再运行最后一条 `git lfs pull`。在 Linux 的 Bash 中，可用 `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Cotomi1/ACT_simple.git`，然后 `cd ACT_simple` 并执行相同的 `git lfs pull`。

如果 `git lfs pull` 长时间没有传输进度，可停止该命令并用本页末尾的备用下载方法。

训练直接读取 `Push T/data/panda_pusht_maniskill/`。46 条示范由 3 条公开 Panda MuJoCo 测试示范、7 条自采示范和 36 条在本项目场景通过复验的 ManiSkill 示范组成。Parquet 已包含 RGB，元信息和回合来源在 `meta/`。

## 2. 配置训练环境

Push T 使用独立的 `act-pusht` 环境。主要版本为 Python 3.10、MuJoCo 3.14.0、LeRobot 0.3.3 和 PyTorch 2.7.1（CUDA 12.8 构建）。

```powershell
conda create -n act-pusht python=3.10 pip -y
conda activate act-pusht
python -m pip install -r "Push T/requirements.txt"
python -m pip check
python -c "import mujoco, torch; print('MuJoCo', mujoco.__version__, 'PyTorch', torch.__version__, 'CUDA', torch.cuda.is_available())"
```

使用 `--device cuda` 前，确认最后打印的是 `CUDA True`。正式训练默认加载 ResNet-18 的预训练权重，首次下载需要联网。已有权重缓存时可以直接复用。

## 3. 先短训，再正式训练

先检查混合训练集的元信息和第一条 Parquet 数据。预期输出 `v2.1 50 46 11894`。

```powershell
python -c "import json; from pathlib import Path; p=Path('Push T/data/panda_pusht_maniskill'); m=json.loads((p/'meta/info.json').read_text()); print(m['codebase_version'], m['fps'], m['total_episodes'], m['total_frames']); assert (p/'data/chunk-000/episode_000000.parquet').open('rb').read(4)==b'PAR1', 'Run git lfs pull'"
```

在训练设备上先用 CPU 做 20 步短训。它读取正式训练集，跳过预训练视觉权重，并用较短的动作块检查数据读取、损失和 checkpoint 保存。

```powershell
python "Push T/train.py" --dataset "Push T/data/panda_pusht_maniskill" --output "Push T/outputs/act_smoke" --device cpu --steps 20 --batch-size 2 --chunk-size 20 --action-steps 5 --no-pretrained-backbone
```

预期看到有限的训练损失，并在 `Push T/outputs/act_smoke/checkpoints/000020/pretrained_model/` 下找到 `model.safetensors`、`config.json` 和保存频率的 `pusht.json`。重新运行时使用新的 `--output` 目录。

正式训练可以从 10,000 步、批量大小 8 开始。显存不足时减小 `--batch-size`。默认配置在 50 Hz 下每次预测 100 步（2 秒），执行前 25 步（0.5 秒）后根据新观测重新预测。

```powershell
python "Push T/train.py" --dataset "Push T/data/panda_pusht_maniskill" --output "Push T/outputs/act_maniskill" --device cuda --steps 10000 --batch-size 8
```

训练输出位于 `Push T/outputs/act_maniskill/checkpoints/010000/pretrained_model/`。训练损失用于检查学习过程，任务成功率由下节的闭环仿真评估给出。

## 4. 在 MuJoCo 中评估模型

仓库包含 Panda 场景、网格、控制器及一条用来恢复场景和相机设置的公开示范。评估命令从 `--seed` 对应的布局开始，ACT 每次根据当前画面和末端位置输出动作。Windows 入口自动使用 GLFW 离屏渲染，Linux 默认使用 EGL，需要设备有可用的图形驱动。

```powershell
$pushtSource = 'Push T/Panda-MuJoCo-PushT'
$pushtExample = 'Push T/Panda-MuJoCo-PushT/data/raw_smoke/episode_000000.hdf5'
$pushtCheckpoint = 'Push T/outputs/act_maniskill/checkpoints/010000/pretrained_model'
python "Push T/infer.py" --source $pushtSource --episode $pushtExample --checkpoint $pushtCheckpoint --seed 1001 --video "Push T/outputs/act_seed1001.mp4"
```

终端会打印成功状态、峰值覆盖率和最终覆盖率。成功要求 T 块覆盖至少 90% 的目标区域并持续 0.5 秒。第一次跑通后，固定一组独立的评估种子，例如 `1001` 到 `1010`，逐一运行并记录结果。用成功回合数除以总回合数报告成功率。对比数据来源时，可以将 `--dataset` 改为 10 条示范的 `Push T/data/panda_pusht`，用同样的训练设置和评估种子比较。

## 5. 重新导出或继续采集

训练用数据已经生成。需要重建这 46 条示范时，从仓库共享的 HDF5 恢复每一步的仿真状态，重新渲染 RGB 并配对对应动作。PowerShell 中运行以下命令，输出到新目录。

```powershell
$pushtSource = 'Push T/Panda-MuJoCo-PushT'
$pushtRawArgs = @('--raw-dir', "$pushtSource/data/raw_smoke", '--raw-dir', 'Push T/data/recordings/raw_local')
foreach ($run in Get-ChildItem 'Push T/data/recordings/maniskill' -Directory | Sort-Object Name) {
    foreach ($part in Get-ChildItem -LiteralPath $run.FullName -Directory | Sort-Object Name) {
        $pushtRawArgs += @('--raw-dir', $part.FullName)
    }
}
python "Push T/data.py" --source $pushtSource @pushtRawArgs --output "Push T/data/panda_pusht_reexport"
```

预期得到同样的 **46 条、11,894 帧和 50 Hz**。仓库还包含完整的 `data/maniskill/PushT-v1.zip`，可用 `adapt_maniskill.py --inspect` 查看三组官方示范。鼠标采集、动作回放和重新适配官方示范的命令见 [Push T README](README.md)。

需要训练包含 Isaac Lab 示范的扩展版时，先按 README 下载、复放和重新导出，再把 `train.py --dataset` 指向 `Push T/data/panda_pusht_with_isaac_lab`。[Isaac Lab 数据适配步骤](README.md#6-加入-isaac-lab-panda-push-t)

## 备用下载方法

从仓库根目录在 PowerShell 中执行。命令按当前提交从 GitHub 下载缺失的 Push T 大文件，校验 SHA-256 后替换 Git LFS 指针。已正确下载的文件会跳过。

```powershell
$commit = (git rev-parse HEAD).Trim()
$files = (git lfs ls-files --json --include='Push T/**' | ConvertFrom-Json).files
foreach ($file in $files) {
    $path = $file.name
    if ((Test-Path -LiteralPath $path) -and ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ieq $file.oid)) { continue }
    if ($file.checkout) { throw "文件与仓库记录不同，请先检查 $path" }
    $urlPath = ($path.Split('/') | ForEach-Object { [uri]::EscapeDataString($_) }) -join '/'
    $url = "https://media.githubusercontent.com/media/Cotomi1/ACT_simple/$commit/$urlPath"
    $tempFile = [IO.Path]::GetTempFileName()
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $tempFile -TimeoutSec 90 -ErrorAction Stop
        if ((Get-FileHash -LiteralPath $tempFile -Algorithm SHA256).Hash -ine $file.oid) {
            throw "下载文件的校验值不匹配 $path"
        }
        Move-Item -LiteralPath $tempFile -Destination $path -Force -ErrorAction Stop
        Write-Output "已下载 $path"
    } finally {
        if (Test-Path -LiteralPath $tempFile) { Remove-Item -LiteralPath $tempFile }
    }
}
```
