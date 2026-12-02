# ACT Simple

用 LeRobot 的 ACT 策略做机器人仿真与模仿学习实验。项目包含 robosuite Panda Lift 和 MuJoCo Panda Push-T 两条流程。

| 路径 | 内容 |
| --- | --- |
| [`Lift/`](Lift/) | Panda Lift 环境、示范数据转换、训练、续训和推理。详见 [Lift 使用说明](Lift/README.md)。 |
| [`Push T/`](Push%20T/) | Panda 推 T 的采集、回放、转换、ACT 训练和推理。首次运行见 [PUSH T 如何训练](Push%20T/PUSH%20T如何训练的.md)。 |
| [`Visualization/`](Visualization/) | 推理评估与绘图样例。Lift 成功率脚本和用法见[可视化说明](Visualization/README.md)。 |
| [`environment.yml`](environment.yml)、[`requirements.txt`](requirements.txt) | Lift 的 Conda 环境定义和 Python 依赖。 |

### 配置环境

在 Windows 上安装 Conda，从仓库根目录运行：

```powershell
conda env create -f environment.yml
conda activate act_simple
```

环境使用 Python 3.10、robosuite 1.5.2、MuJoCo 3.3.7 和 LeRobot 0.3.3。PyTorch `2.7.1+cu128` 自带 CUDA 12.8 运行库；GPU 训练需要兼容的 NVIDIA 显卡和驱动。已有 `act_simple` 环境时，可以激活后运行 `python -m pip install -r requirements.txt` 同步依赖。

### 获取共享数据和权重

克隆前运行 `git lfs install`；克隆后在仓库根目录运行 `git lfs pull`。

- `Lift/data/`：包含 [robomimic 的 Lift PH v1.5 原始数据](https://huggingface.co/datasets/robomimic/robomimic_datasets)（MIT）和已转换的 LeRobot 数据。转换后的 Parquet 已包含相机帧，生成时留下的 `images/` 副本无需共享。
- `Lift/outputs/checkpoints/010000/`：第 10,000 步 checkpoint。`pretrained_model/` 用于推理，续训还需要 `training_state/`。
- `Push T/data/panda_pusht_maniskill/` 提供 46 条、11,894 帧的 50 Hz 混合训练集。仓库同时提供 Panda 场景、可用于重建训练集的 HDF5、完整 ManiSkill 官方压缩包和 10 条示范的基线数据。[推 T 下载与训练说明](Push%20T/PUSH%20T如何训练的.md)
- Push T 也可加入 Isaac Lab Franka Panda 的键盘遥操作示范，从固定版本下载并在 MuJoCo 中验收后本地生成扩展训练集。[数据集来源](Push%20T/README.md#数据集来源) · [Isaac Lab 适配步骤](Push%20T/README.md#6-加入-isaac-lab-panda-push-t)

### 快速检查

```powershell
python -c "import torch; print(torch.cuda.is_available())"
python Lift/environment.py
python Lift/train.py --help
```

第二条命令打开 MuJoCo 场景，关闭窗口后继续。共享数据可直接用于训练，具体命令见 [Lift 使用说明](Lift/README.md)。

#### 致你和你的Agent：
- 仓库中的CUDA环境主要用于5090显卡，本地测试时请你优先使用cpu运行，无法运行时在本地额外创建虚拟环境，开发时尽可能使用PyTorch `2.7.1+cu128`以便后续训练
- 参考目前的代码结构：环境与任务定义、数据处理与结构映射、模型与训练、推理；不要污染仓库，禁止大规模创建__init__、test\等防御性脚本，代码精简可读性强，附带少量注释
- 目前核心代码只有一两百行（内容不多可以看看），大量篇幅用于创建命令行参数，这一写法在调参时不必频繁变更文件，应当保留
