# 实验 1 · 80/40 的动作块交接

在 RTX 4060 Laptop GPU 上运行 MuJoCo 3.14.0 和 LeRobot 0.3.3。使用同一份 522 条外部示范 90k checkpoint，在内存中截取 80 个原始解码器查询。固定执行 40 步、50 Hz、每局最多 40 秒。覆盖率达到 90% 并连续保持 0.5 秒计成功。复用已经核对的硬切换 100 局，另外运行三种设置各 100 局，种子均为 3501–3600。这批布局已用于机制诊断。各组不加停稳或近目标缩窗。[配置和校验哈希](manifest.json)

5 步余弦在相同执行时刻融合旧块剩余预测与新块预测。锚点组用控制器实际发出的最后两个 XY 指令估算速度。换块首步延续这个速度，随后用 smoothstep 把权重连续交给新块预测，第 3 或第 5 个修正步之后直接执行新块。保留控制器的每步 5 mm 限速。逐局校验锚点首步和两个上一拍指令的一阶外推相符，修正窗口结束后目标与原 ACT 输出一致。[推理代码](../../scripts/infer.py) · [批量评估](../../scripts/evaluate.py)

| 交接方法 | 成功数 | 救回／丢失 | 换块首步目标跳变 P95（mm） | 换块首步／前 6 步实测推头二阶差分 P95（mm） | 前 6 步推头折返率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 硬切换 | 53/100 | 基准 | 27.28 | 2.12／2.42 | 4.70% |
| 5 步余弦 | 45/100 | 11／19 | 4.85 | 0.86／2.06 | 3.06% |
| 3 步锚点 | 46/100 | 10／17 | 3.83 | 0.84／2.32 | 4.66% |
| 5 步锚点 | 49/100 | 12／16 | 3.94 | 0.87／2.08 | 3.40% |

P95 先按每局计算，再取跨局中位数。换块前 6 步包含换块当步和随后 5 步。推头连续两步位移均至少 0.2 mm 且夹角至少 120° 计一次折返。救回是硬切换失败、对照成功，丢失是硬切换成功、对照失败。

5 步锚点在三个衔接配置中成功数最高，仍比硬切换少 4 局。它将首步目标跳变从 27.28 mm 降到 3.94 mm，前 6 步折返率从 4.70% 降到 3.40%，但持续接触后峰值低于 90% 的失败从 39 局增到 47 局。3 步锚点的首步更平滑，前 6 步折返率仍是 4.66%，和原硬切换的 4.70% 接近。选择后续成功率基线时保留硬切换。三个配对精确 McNemar 检验的 p 值均大于 0.20。[汇总](summary.csv) · [400 局逐种子结果](results_by_seed.csv)

## 复现命令

在已配置 MuJoCo 和 LeRobot 的项目根目录运行。先生成权重派生目录，用下方的 四组命令 对照重新执行；本轮已有的硬切换记录可以复用。评估目录需要使用新路径。

```powershell
$root = 'E:/Table/ACT/pusht_handoff_reproduce'
$weights = "$root/pred80"
python "Push T/scripts/resize_act_chunk.py" --checkpoint "E:/Table/ACT/090000/pretrained_model" --output $weights --chunk-size 80 --action-steps 40
$common = @('--checkpoint', $weights, '--device', 'cuda', '--fps', '50', '--action-steps', '40', '--seeds', '3501', '3600')
python "Push T/scripts/evaluate.py" @common --output "$root/hard"
python "Push T/scripts/evaluate.py" @common --output "$root/cosine5" --chunk-blend-steps 5 --chunk-blend-curve cosine
python "Push T/scripts/evaluate.py" @common --output "$root/anchor3" --chunk-anchor-steps 3
python "Push T/scripts/evaluate.py" @common --output "$root/anchor5" --chunk-anchor-steps 5
```
