# Push-T 下一轮训练指南

## 当前任务｜提交前统一评测与短历史等预算对照

**训练机 Codex 只执行本节 1–5。** 第 6 节是后续研发计划。下方历史实验已完成，不要重跑 10k 或从零训练 75k。先盘点权重、数据、历史测试种子和已有结果，能复用就复用。只在缺少普通 ACT 5k 中间权重时补训一次。缺少其他权重时列出受影响的组，继续完成可运行组，不用相近模型替代。

### 1. 锁定问题和组别

主版本预先定为 E。所有组在同一台 5090、同一份 MuJoCo 3.14.0 场景、LeRobot 0.3.3、50 Hz、96×96 俯视 RGB 和实测推头 XY 下评估。每局 2,000 步（40 秒），目标交集面积占目标面积至少 90% 连续 25 步算成功，成功立即结束。除 G 外均按固定窗口硬切换，全部关闭时序集成、平滑、覆盖率退步触发和达标停稳。G 仅根据实测推头折返触发。禁止将物块真值输入策略。

| 组 | 权重 | 预测 / 执行 | 主要比较 |
|---|---|---|---|
| A | 历史 528 条 75k | 100/25 | 历史基线，A 与 E 对比系统总改进 |
| B | 同 A | 100/40 | A 与 B 比执行窗口 |
| C | 纯人工 546 条 R4 70k | 90/60 | 队友原方案 |
| D | 同 C | 90/40 | C 与 D 比执行窗口，D 与 E 比较两条训练路线 |
| **E** | **混合 1,068 条从头训练 70k** | **90/40** | **正式版本与推理消融基线** |
| F | 混合 60k + 短历史 5k | 90/40 | F 与 E 比候选方案 |
| G | 同 E | 90/40 → 90/10 一次 → 90/40 | G 与 E 比折返重规划 |
| H | 混合 60k + 普通 ACT 5k | 90/40 | **F 与 H 才能比较同起点同预算的历史模块** |

共 8 组 × 100 局。优先完成 E、A、F、H，其余组按表补齐。不要用混合 B 路线的累计 70k 或 70k + 短历史替代 E、F。D 与 E 的训练随机性和示范构成均可能不同。

### 2. 寻找权重并补齐普通 5k

在仓库根目录同一 PowerShell 窗口依次执行。先确认 main 与本指南一致，保留未提交工作。脚本路径按训练机既有记录填写。历史 75k 也可从本机 E 盘 Table/ACT/075000/pretrained_model 传入。人工 R4 见[队友分支](https://github.com/Cotomi1/ACT_simple/tree/pusht-human546/Push%20T/human_only_546)，按该分支说明取得真实权重，避免使用 Git LFS 指针。无需切换当前工作区。E 可从[原提交权重发布页](https://github.com/Cotomi1/ACT_simple/releases/tag/pusht-original-submission-70k)获取。

```powershell
conda activate act-pusht
$ErrorActionPreference = 'Stop'
$dataRoot = 'D:/mujoco/ACT/outputs/pusht_B_human546_mixed1068'
$dataset = Join-Path $dataRoot 'external522_human546'
$ck = Join-Path $dataRoot 'fresh_mixed1068_R4_c90_100k/checkpoints'
$base60 = Join-Path $ck '060000/pretrained_model'
$base70 = Join-Path $ck '070000/pretrained_model'
$prior = Join-Path $PWD 'Push T/outputs/pusht_act_history_from60k_10k'
$hist5 = Join-Path $prior 'history/checkpoints/005000/pretrained_model'
$plain5 = Join-Path $prior 'plain/checkpoints/005000/pretrained_model'
$old75 = 'D:/mujoco/ACT/075000/pretrained_model'
$human = 'Push T/human_only_546/checkpoints/round4_c90_kl2_nopause_70k/checkpoints/070000/pretrained_model'
$run = Join-Path $PWD 'Push T/outputs/pusht_final_paired_v1'
foreach ($dir in @($old75,$human,$base60,$base70,$hist5,$plain5)) {
    $file = Join-Path $dir 'model.safetensors'
    if (Test-Path -LiteralPath $file) {
        Get-FileHash -LiteralPath $file -Algorithm SHA256 | Format-List Path,Hash
    } else { Write-Warning "待定位 $dir" }
}
```

对照[上一轮清单](eval_results/pusht_act_history_from60k_10k/manifest.json)，核实各目录的 model.safetensors、config.json、场景与频率元信息。路径变更时先修正变量。上轮也可能保存在 D:/mujoco/ACT/outputs/pusht_act_history_from60k_10k。记录人工 R4 与普通 5k 哈希及训练来源。

| 权重 | 预期 SHA-256 |
|---|---|
| A/B | b39b2c89ed2ad1c35274bf94469f4956a2c7ab062f732558aeaafffd746e2afe |
| 混合 60k | d44b53bf8955df14a1c7850e3ba979a3495a95268f6f928931acbdd464c648af |
| E/G | bf8a817e0e54579828ed70d66a9fc8f444cafd234b00070c6f59fc740d2eeb97 |
| F | 36f132b84e1fc6ff3eeea4e0eb682b5714afce8ceb54b2fc7c32aa639686ad50 |

**仅在 H 确认缺失时执行下一段。** 先查上轮 plain/checkpoints/005000 和备份。若需补训，核对上轮配置、训练种子、采样、数据版本与学习率调度。沿用混合 60k、全量 1,068 条 / 586,916 帧、新 AdamW、KL 2、batch 32、学习率和骨干学习率 3e-6，不加历史支路。若原调度依赖总步数，保留原 10k 计划并取中间 5k。记录任何无法对齐的设置。

```powershell
if ((Get-FileHash -LiteralPath (Join-Path $base60 'model.safetensors')).Hash -ne 'd44b53bf8955df14a1c7850e3ba979a3495a95268f6f928931acbdd464c648af') { throw '混合 60k 不匹配' }
$extra = Join-Path $run 'plain_from60k'
$extra5 = Join-Path $extra 'checkpoints/005000/pretrained_model'
if (!(Test-Path (Join-Path $plain5 'model.safetensors'))) {
    if (!(Test-Path -LiteralPath $extra)) {
        $train = @('--dataset',$dataset,'--mixed-1068','--init-from',$base60,'--device','cuda',
                   '--steps','5000','--save-freq','2500','--batch-size','32','--learning-rate','3e-6','--fast-data')
        python 'Push T/scripts/train.py' @train --output $extra
        if ($LASTEXITCODE -ne 0) { throw 'H 补训失败，检查日志后单独恢复' }
    }
    $plain5 = $extra5
}
```

### 3. 冻结初态和评测入口

- 候选新种子 **12001–12100**。先对照仓库各分支与训练机旧清单、逐局 CSV、可取得的示范起点。发现重复则在查看新结果前改用未使用的连续 100 个种子，所有组共用同一区间。无法检查的示范起点在报告中标明。开发排错用 2201，不计入正式成绩。
- 将种子、初始 T 位姿、推头 XY、目标位姿、场景文件哈希、代码提交、环境、权重哈希、执行长度和成功判据保存为 manifest。可在评估前用同一个环境按种子调用 env.reset(seed=seed)，读取 block_pose、tip_xy 和 env.target_pose。初态在第一次动作前记录，不能用第一步之后的推头轨迹代替。锁定后不按成绩换种子、换权重或调参。
- G 使用[归档的折返入口](https://github.com/Cotomi1/ACT_simple/blob/6359bf86cb1fdf2742ddfdf2288de42d56c1b21c/Push%20T/scripts/evaluate_submission.py)。只取该文件，用 main 的 evaluate、infer 和环境，确保各组统一输出 end_seconds。归档入口检测过去 80 步折返并在下一控制步重新预测，恢复执行 10 步后回到 40 步。先用 2201 验证 E/G 在触发前轨迹一致。下载失败只影响 G，可从归档分支复制同一文件并校验。

```powershell
$first = 12001
$last = $first + 99
New-Item -ItemType Directory -Path $run -Force | Out-Null
$gScript = Join-Path $run 'evaluate_submission.py'
$gUrl = 'https://raw.githubusercontent.com/Cotomi1/ACT_simple/6359bf86cb1fdf2742ddfdf2288de42d56c1b21c/Push%20T/scripts/evaluate_submission.py'
$gHash = '4211961029e614e9ae096cb4dcb602eab0549e4931fedeec74cdd87f391c70e5'
if (!(Test-Path -LiteralPath $gScript)) {
    try { Invoke-WebRequest -Uri $gUrl -OutFile $gScript -UseBasicParsing }
    catch { Write-Warning "G 暂不可用 $_" }
}
$models = [ordered]@{E=$base70; A=$old75; F=$hist5; H=$plain5; B=$old75; C=$human; D=$human; G=$base70}
$window = @{A=25; B=40; C=60; D=40; E=40; F=40; G=40; H=40}
$gEntry = "import sys,runpy; sys.path.insert(0,'Push T/scripts'); path=sys.argv.pop(1); runpy.run_path(path,run_name='__main__')"
```

### 4. 先试跑，再正式评估

先执行下段定义函数并跑每组 1 局。检查 results.csv 的预测长度、执行窗口、50 Hz、关闭融合及每局 traces 文件。若个别组失败，单独修复后继续，不影响其他组。每个输出目录只写一次。重复执行前核对先前结果的配置和哈希，已有目录但缺少完整结果时，保留原目录并另设新路径补测缺失种子。

```powershell
function Invoke-PushTFinalEvaluation([string]$phase, [int]$lo, [int]$hi) {
    foreach ($id in $models.Keys) {
        $dir = $models[$id]
        $out = Join-Path $run "$phase/$id"
        if (!(Test-Path (Join-Path $dir 'model.safetensors'))) { Write-Warning "$id 缺权重"; continue }
        if (Test-Path -LiteralPath $out) { Write-Warning "$id 已有目录，请核验 $out"; continue }
        $options = @('--checkpoint',$dir,'--device','cuda','--fps','50','--steps','2000',
                     '--seeds',"$lo","$hi",'--action-steps',"$($window[$id])",'--output',$out)
        if ($id -eq 'G') {
            if (!(Test-Path $gScript) -or (Get-FileHash -LiteralPath $gScript).Hash -ne $gHash) {
                Write-Warning 'G 脚本缺失或哈希不符'; continue
            }
            python -c $gEntry $gScript @options
        } else {
            python 'Push T/scripts/evaluate.py' @options
        }
        if ($LASTEXITCODE -ne 0) { Write-Warning "$id 失败，需补测"; continue }
        $rows = @(Import-Csv -LiteralPath (Join-Path $out 'results.csv'))
        $ids = @($rows | ForEach-Object { [int]$_.seed } | Sort-Object)
        if (($ids -join ',') -ne (($lo..$hi) -join ',')) { Write-Warning "$id 种子不完整"; continue }
        $wins = @($rows | Where-Object { $_.success -eq 'True' -and [double]$_.end_seconds -le 40 }).Count
        "$phase $id $wins/$($rows.Count)"
    }
}
Invoke-PushTFinalEvaluation 'smoke' 2201 2201
```

确认试跑、权重和清单无误后，仅保留通过检查的组。若某组不通过，先从本次 $models 移除该组并记录待补原因。确认 $first、$last 与冻结清单相同，再执行正式评测。

```powershell
Invoke-PushTFinalEvaluation "test_${first}_${last}" $first $last
```

### 5. 训练机需要交回的证据

1. 每组核对恰好 100 个相同初态，输出 manifest.json、逐局 results_by_seed.csv、summary.csv、paired_comparisons.csv 和 README。缺组或中断单列，不以失败填充。报告 40 秒内持续成功数及 Wilson 95% 区间、平均峰值与最终覆盖率、成功局用时中位数、实际推头折返及每千步折返数。保持与历史一致的折返判定并写清阈值。以种子配对，列 A→E、A→B、C→D、D→E、E→F、E→G、H→F 的救回、丢失、净变化及双侧精确 McNemar 检验。
2. **复盘已有 9301–9400 轨迹**。优先核对 F 的 9331、9337、9358，对照同种子 E、短历史 10k 与普通 10k。分开统计峰值低于 80%、80% 至不足 90%、达到 90% 未保持的失败数。以换块前后 0.2 秒和同阶段块内时段作比较，报告推头实际折返、接触丢失、T 中心距离、最小角差、覆盖率变化。现有 100 秒轨迹可截取前 2,000 步计算 40 秒覆盖率，不能直接引用 100 秒终值。
3. 主版本选 1 个成功、2–3 个不同类型失败案例，注明种子和关键时刻，留存逐帧轨迹、曲线和可复现命令。新终测只做报告，推理改动继续使用开发集。回传缺失权重、失败命令和下一步，不上传大权重、完整 traces、视频、缓存和 outputs。轻量报告建议放在 Push T/eval_results/pusht_final_paired_v1/，保留历史文件。

### 6. 研发备选，当前不自动执行

仅在诊断后另开实验。T0 普通 ACT 和 T1 短历史复用 H、F。T2 在连续推动且无填充的同一回合比较相隔 40 步的两次预测，旧块索引 40–44 对齐新块 0–4，加入小权重一致性损失，排除示范主动转向片段。T3 在有可靠位姿标签时仅提高成功精调片段采样概率。T4 仅在单项有效后尝试组合。T2–T4 尚需实现，不能直接传入现有训练脚本。统一混合 60k 起点、追加 5k、batch 32、学习率 3e-6、KL 2，先比较开发集成功率、覆盖率和真实折返，再为新候选另选未使用初态。不要复用本轮终测挑选参数。

---


## 历史实验（已完成）　混合 60k 加短历史，追加 10,000 步

本轮沿用 **522 条外部示范 + 546 条人工示范**的混合集，共 586,916 帧、50 Hz。以同一次混合从零训练的 `060000/pretrained_model` 为起点，加上短历史支路后，用新 AdamW 追加 **10,000 次更新**。`010000` 是本轮追加步数，两阶段合计更新 70,000 次。短历史输入仍是上一控制步限幅后的命令和最近 5 步的实测推头位移。

| 组别 | 用途 |
| --- | --- |
| 混合 60k 原权重 | 测出本轮的起点 |
| 已有混合 70k 原权重 | 当前模型对照，比较同为约 70k 次更新的结果 |
| **混合 60k + 短历史 10k** | 本轮主实验，保存追加 2.5k、5k、7.5k、10k 四个检查点 |
| 混合 60k + 普通 ACT 10k（可选） | 与主实验使用同一初始化、优化器、学习率和采样规则，用于单独判断短历史的贡献 |

### 1. 在 5090 上训练

在训练机的仓库根目录，用上一轮跑通的环境。先同步 `main`，再在同一个 PowerShell 窗口按顺序运行本节的三段命令。下面使用上轮实验记录中的训练机路径，若目录搬过，修改 `$dataRoot` 和 `$run`。

```powershell
conda activate act-pusht
$dataRoot = 'D:/mujoco/ACT/outputs/pusht_B_human546_mixed1068'
$dataset = Join-Path $dataRoot 'external522_human546'
$checkpoints = Join-Path $dataRoot 'fresh_mixed1068_R4_c90_100k/checkpoints'
$base60 = Join-Path $checkpoints '060000/pretrained_model'
$base70 = Join-Path $checkpoints '070000/pretrained_model'
$run = 'D:/mujoco/ACT/outputs/pusht_act_history_from60k_10k'

$expected60 = 'd44b53bf8955df14a1c7850e3ba979a3495a95268f6f928931acbdd464c648af'
$expected70 = 'bf8a817e0e54579828ed70d66a9fc8f444cafd234b00070c6f59fc740d2eeb97'
if ((Get-FileHash -LiteralPath (Join-Path $base60 'model.safetensors')).Hash -ne $expected60) {
    throw '请核对起点是否为混合 1,068 条从零训练的 60k 权重。'
}
if ((Get-FileHash -LiteralPath (Join-Path $base70 'model.safetensors')).Hash -ne $expected70) {
    throw '请核对对照是否为同一轮混合训练的 70k 权重。'
}

$train = @('--dataset', $dataset, '--mixed-1068', '--init-from', $base60, '--device', 'cuda',
           '--steps', '10000', '--save-freq', '2500', '--batch-size', '32',
           '--learning-rate', '3e-6', '--fast-data')
python 'Push T/scripts/train.py' @train --action-history --output (Join-Path $run 'history')
if ($LASTEXITCODE -ne 0) { throw '短历史组训练失败。' }

# 可选的同预算普通 ACT 对照，需单独运行时取消下一行注释。
# python 'Push T/scripts/train.py' @train --output (Join-Path $run 'plain')
```

两组微调沿用 `KL=2` 和 90 步预测长度，短历史组的 ACT 主网络与历史支路一起更新。训练输出保留 `training_state`，方便中断时恢复。如果要续跑短历史组，从已有完整检查点传入 `--resume`，另指定新的输出目录。`--steps 10000` 仍指本轮累计追加步数，并省去 `--init-from`、`--action-history` 和 `--learning-rate`，让保存的配置和优化器接续运行。

### 2. 开发集选型

在 `2201–2230` 评估四个短历史检查点与两个原权重。每局 40 秒，统一 **90/40 硬切换、50 Hz**。覆盖率至少 90% 且连续保持 0.5 秒计为成功。先按成功数选检查点，打平比较平均最终覆盖率。

```powershell
$models = [ordered]@{base60k = $base60; base70k = $base70}
foreach ($step in @('002500', '005000', '007500', '010000')) {
    $models["history_$step"] = Join-Path $run "history/checkpoints/$step/pretrained_model"
}
$plain10 = Join-Path $run 'plain/checkpoints/010000/pretrained_model'
if (Test-Path -LiteralPath (Join-Path $plain10 'model.safetensors')) {
    $models['plain_010000'] = $plain10
}
$dev = @('--device', 'cuda', '--fps', '50', '--action-steps', '40',
         '--steps', '2000', '--seeds', '2201', '2230')
foreach ($name in $models.Keys) {
    python 'Push T/scripts/evaluate.py' @dev --checkpoint $models[$name] --output (Join-Path $run "dev/$name")
    if ($LASTEXITCODE -ne 0) { throw "$name 开发集评估失败。" }
}
```

### 3. 锁定后做百局配对

预留 `9301–9400` 给本轮配对。先锁定开发集入选步数，再运行下面的命令。主实验的最终 `010000` 固定参加百局评估，入选步数较早时一并评估。各组沿用开发集推理设置，单局最多 100 秒，按实际达标时刻统计 40、80、100 秒的成功数。

```powershell
$selected = '010000'  # 按开发集结果填写并锁定
$finalists = [ordered]@{base60k = $base60; base70k = $base70; history_010000 = $models['history_010000']}
if ($selected -ne '010000') {
    $finalists["history_$selected"] = $models["history_$selected"]
}
if ($models.Contains('plain_010000')) {
    $finalists['plain_010000'] = $models['plain_010000']
}
$test = @('--device', 'cuda', '--fps', '50', '--action-steps', '40',
          '--steps', '5000', '--seeds', '9301', '9400')
foreach ($name in $finalists.Keys) {
    $out = Join-Path $run "test/$name"
    python 'Push T/scripts/evaluate.py' @test --checkpoint $finalists[$name] --output $out
    if ($LASTEXITCODE -ne 0) { throw "$name 百局评估失败。" }
    $rows = Import-Csv -LiteralPath (Join-Path $out 'results.csv')
    foreach ($seconds in @(40, 80, 100)) {
        $count = @($rows | Where-Object { $_.success -eq 'True' -and [double]$_.end_seconds -le $seconds }).Count
        "$name ${seconds}s $count/$($rows.Count)"
    }
}
```

保存各组的训练日志、配置和权重 SHA-256、开发集及百局 `results.csv`。报告以 **40 秒成功数**为主，同时列出 80、100 秒成功数、平均峰值和最终覆盖率、同种子救回与丢失，以及达到 90% 后未保持满 0.5 秒的局数。保留失败轨迹，重点对齐第一次到达 90% 前后的换块、推头与 T 块位姿。未运行同预算普通微调对照时，将 60k + 短历史与现成 70k 的差异理解为两条训练路线的差异。

### 本机实测（2026-12-10，RTX 5090 D v2）

训练机按本节命令完成短历史组与同预算普通组，各 10,000 步约 6 分 25 秒（`--fast-data` 批量取数，`data_s` 约 0.007 秒/步）。起点 60k 与对照 70k 的权重哈希都与上面的期望值一致。

| 权重 | 开发集 2201–2230（40 秒） | 百局 9301–9400（40／80／100 秒） | 平均最终 |
| --- | ---: | --- | ---: |
| 混合 60k | 15/30 | 42／42／42 | 81.2% |
| 混合 70k | 25/30 | 73／80／81 | 83.3% |
| **history 005000** | **21/30** | **79／82／82** | **87.2%** |
| history 010000 | 12/30 | 62／66／68 | 87.3% |
| plain 010000 | 19/30 | 58／63／64 | 83.8% |

开发集锁定 **history 005000**。按逐局 CSV 重算，40 秒相对混合 70k 成功 79 对 73，救回 16、丢失 10，配对精确检验 p≈0.327。100 秒为 82 对 81，救回 11、丢失 10。原报告的 73.3%–88.3% 和 72.2%–87.5% 对应 100 秒，40 秒 Wilson 95% 区间分别为 70.0%–85.8% 和 63.6%–80.7%。平均最终覆盖率按成功或最长 100 秒结束时统计。

同起点追加 10k 的短历史与普通组在 40 秒为 62 对 58。短历史 5k 与普通 10k 预算不同，不能由此单独归因于历史模块。见[逐局结果](eval_results/pusht_act_history_from60k_10k/blind_results_by_seed.csv)。

## 上轮实验　从混合 70k 微调短历史 ACT

本轮比较三份策略。同一份混合 70k 直接评估作为参考，普通 ACT 与短历史 ACT 各从该权重初始化，重新使用 AdamW 追加 5,000 步。微调组都使用原来的 **1,068 条示范、586,916 帧、50 Hz**，batch size 32，学习率和骨干学习率 `3e-6`，沿用 checkpoint 的 `KL=2`。两组使用同一个 LeRobot 数据读取器和采样设置。

短历史支路输入为上一控制步限幅后的命令与当前推头位置的差，以及最近 5 个控制步的实测推头位移。它将一个零初始化的残差加到 ACT 已有的推头状态嵌入上。训练在当前 episode 取历史，前 5 帧屏蔽支路。90 步回归目标及尾部 padding 沿用原定义。推理在每个 episode 重置历史，并用仿真实际下发的限幅命令构造输入。

### 5090 微调命令

在训练机的项目根目录运行 PowerShell。使用已经配置的 Push-T 环境，评估时 MuJoCo 需与场景文件一致，本项目为 3.14.0。把本机修改后的 [训练入口](scripts/train.py)、[历史支路](scripts/action_history.py)、[推理入口](scripts/infer.py) 和 [评估入口](scripts/evaluate.py) 同步到训练机对应目录。两台机器的 `scripts/data.py` 和 `scripts/environment.py` 也应使用同一版本。

将下面三个路径改为训练机上的实际位置。`$dataset` 指向原来训练 70k 用过的混合集，不指向仅有 522 条的外部数据目录。

需要补下载初始化权重时，可从 [70k 推理权重 Release](https://github.com/Cotomi1/ACT_simple/releases/tag/pusht-original-submission-70k) 解压并使用其中的 `pretrained_model`。

```powershell
conda activate act-pusht
$dataset = 'D:/mujoco/ACT/outputs/pusht_B_human546_mixed1068/external522_human546'
$base = 'D:/实际路径/checkpoints/070000/pretrained_model'
$run = 'D:/mujoco/ACT/outputs/pusht_act_history_5k'

$expected = 'bf8a817e0e54579828ed70d66a9fc8f444cafd234b00070c6f59fc740d2eeb97'
if ((Get-FileHash -LiteralPath (Join-Path $base 'model.safetensors')).Hash -ne $expected) {
    throw '请检查 $base 是否指向混合 70k 的 pretrained_model。'
}

$train = @('--dataset', $dataset, '--mixed-1068', '--init-from', $base, '--device', 'cuda',
           '--steps', '5000', '--save-freq', '2500', '--batch-size', '32', '--learning-rate', '3e-6')
python 'Push T/scripts/train.py' @train --output (Join-Path $run 'plain')
if ($LASTEXITCODE -ne 0) { throw '普通 ACT 对照组训练失败。' }
python 'Push T/scripts/train.py' @train --action-history --output (Join-Path $run 'history')
if ($LASTEXITCODE -ne 0) { throw '短历史 ACT 组训练失败。' }
```

`002500`、`005000` 是从 70k 初始化后的追加步数。训练入口会检查 `--mixed-1068` 所需的数据规模与采样频率。已核对数据来源时直接复用训练机上的原目录。

### 评估与选型

在开发集同时评估原 70k 和两组各自的两个 checkpoint。统一用 **预测 90 步、执行 40 步、硬切换**，每局 40 秒。使用覆盖率至少 90% 并连续保持 0.5 秒的成功判据。

```powershell
$dev = @('--device', 'cuda', '--action-steps', '40', '--steps', '2000', '--seeds', '2201', '2230')
python 'Push T/scripts/evaluate.py' @dev --checkpoint $base --output (Join-Path $run 'dev/base70k')
if ($LASTEXITCODE -ne 0) { throw '70k 基线评估失败。' }
foreach ($group in @('plain', 'history')) {
    foreach ($step in @('002500', '005000')) {
        $checkpoint = Join-Path $run "$group/checkpoints/$step/pretrained_model"
        python 'Push T/scripts/evaluate.py' @dev --checkpoint $checkpoint --output (Join-Path $run "dev/${group}_$step")
        if ($LASTEXITCODE -ne 0) { throw "$group $step 评估失败。" }
    }
}
```

每组先按开发集成功数选 checkpoint，打平时看平均最终覆盖率。锁定后再跑预留的 100 个种子 `9101–9200`。下面的两个步数字符串按开发集结果填写。三组在同一批初态最多运行 100 秒，使用逐局 CSV 的 `end_seconds` 同时统计 40 秒、80 秒及 100 秒成功数。

```powershell
$plainStep = '005000'
$historyStep = '005000'
$models = [ordered]@{
    base70k = $base
    plain = (Join-Path $run "plain/checkpoints/$plainStep/pretrained_model")
    history = (Join-Path $run "history/checkpoints/$historyStep/pretrained_model")
}
$test = @('--device', 'cuda', '--action-steps', '40', '--steps', '5000', '--seeds', '9101', '9200')
foreach ($name in $models.Keys) {
    $out = Join-Path $run "test/$name"
    python 'Push T/scripts/evaluate.py' @test --checkpoint $models[$name] --output $out
    if ($LASTEXITCODE -ne 0) { throw "$name 配对评估失败。" }
    $results = Import-Csv -LiteralPath (Join-Path $out 'results.csv')
    foreach ($seconds in @(40, 80, 100)) {
        $wins = @($results | Where-Object { $_.success -eq 'True' -and [double]$_.end_seconds -le $seconds }).Count
        "$name ${seconds}s $wins/$($results.Count)"
    }
}
```

三组保留 `results.csv`、`traces` 和训练日志。先比较同种子的成功局数、峰值及最终覆盖率，再查看换块后实际推头的折返。如果折返减少但 40 秒成功数下降，应在报告里分别呈现。

### 本机实测（2026-12-10，RTX 5090 D v2）

训练机按上面的命令完成两组微调，各 5,000 步约 4 分 15 秒。批量取数 `--fast-data` 已补进公开版 `train.py`，并对 55 帧 × 5 个键（含回合边界）与 LeRobot 逐条加载器逐项核对一致。开发集锁定 plain `005000`、history `002500`，随后在预留种子 `9101–9200` 各跑 100 局，上限 100 秒。

| 权重 | 开发集 2201–2230（40 秒） | 盲测 9101–9200（40／80／100 秒） | 盲测平均最终 |
| --- | ---: | --- | ---: |
| 混合 70k 参考 | 25/30 | **80／83／86** | 84.4% |
| plain 005000 | 25/30 | 75／76／76 | 85.2% |
| history 002500 | 26/30 | 79／82／82 | **86.1%** |

同种子配对：history 对 70k 救回 10、丢失 14（净 −4），平均最终 +1.7pp；plain 对 70k 救回 10、丢失 20（净 −10）。短历史对普通 ACT 在同预算下为 **79 对 75**（救回 18、丢失 12）。

结论：两组 5,000 步微调都未超过冻结的混合 70k，**保留 70k 作为候选**。短历史支路在同预算下明确优于普通 ACT，收益体现在覆盖率和接触后推进，尚未转化为成功局数。开发集 26/30 与盲测 79/100 方向不一致，说明 30 局开发集不足以分辨 1–4 局的差异。逐局结果与复现说明见 [eval_results/pusht_act_history_5k](eval_results/pusht_act_history_5k/README.md)。

## 历史实验｜522 条外部示范 + 546 条人工示范

本轮把纯外部数据 `all_sources_yueduduo` 与单人统一推法的 `human_only_verified_v2` 合并为 **1,068 条、586,916 帧、50 Hz**。两个数据源都使用 96×96 俯视 RGB、实测推头 XY 和米制绝对目标 XY。外部 **307,782 帧**，人工 **279,134 帧**。按训练起始帧均匀采样时，人工约占 **47.6%**。本轮只使用这两份指定数据。目标是检验外部示范能否补充边界与大角度场景，同时保留人工模型的接触与对齐表现。[522 条外部数据说明](README.md) · [546 条人工数据和 60k 权重](https://github.com/Cotomi1/ACT_simple/tree/8fa6256856bf24825478c0c9ba67569129d94309/Push%20T/human_only_546)

| 组 | 数据 | 起点与预算 |
| --- | --- | --- |
| U · 同机基准 | 546 条人工数据训练的现成模型 | 纯人工 60k 冻结权重，直接评估 |
| A · 同预算对照 | 同一份 546 条／279,134 帧人工示范 | 从纯人工 60k 初始化，新 AdamW，batch 32，追加 10,000 次更新 |
| B · 本轮混合组 | 522 条外部 + 546 条人工，共 586,916 帧 | 同 A，唯一实验变量是训练数据 |

A、B 均使用训练种子 **1001**、学习率与骨干学习率 **`3e-6`**、`KL=10`、`dropout=0.1`，维持原 ResNet-18、预测 **60 步**和保存默认执行 **35 步**。首轮保留示范里的停稳帧，关闭中途停顿过滤，先测试混合本身。每 **2,500 次更新**保存一次。`--init-from` 从旧权重建立新优化器，产物名 `002500–010000` 表示**本轮追加的更新数**。实际评估统一使用**执行 40 步 + 5 步余弦**。按此配置，队友报告原 60k 在开发集成功 **24/30**，在 `3501–3550` 成功 **38/50**。[纯人工最佳配置及评估参数](https://github.com/Cotomi1/ACT_simple/blob/8fa6256856bf24825478c0c9ba67569129d94309/Push%20T/human_only_546/README.md)

### 1. 训练机准备

从训练机的 `ACT_simple` 主仓库根目录运行 PowerShell。训练环境使用 **Python 3.10、MuJoCo 3.14.0、LeRobot 0.3.3**，完整依赖见 [requirements.txt](requirements.txt)。主仓库的转换和评估命令已对照 **`7142070`** 核验。人工分支提供 HDF5、已导出的人工训练集、60k 权重及快速训练器。先复用训练机已有的人工分支目录，并确认对应提交。需要获取时另用一个目录。按训练机实际盘符修改下面的 `$runRoot` 和 `$humanRepo`。[已核对的主仓库版本](https://github.com/Cotomi1/ACT_simple/tree/714207036da2576dc5ae0b3d138a823b2575cdd6)

```powershell
conda activate act-pusht
$repo = (Get-Location).Path
$runRoot = 'D:/pusht_runs/human546_external522_v1'
$humanRepo = 'D:/ACT_simple_pusht_human546'
$humanRef = '8fa6256856bf24825478c0c9ba67569129d94309'
$humanRel = 'Push T/human_only_546'
$ckptRel = "$humanRel/checkpoints/round1_c60_kl10_60k/checkpoints/060000/pretrained_model"
$env:HF_DATASETS_CACHE = Join-Path $runRoot 'cache/huggingface_datasets'

if (-not (Test-Path -LiteralPath "$humanRepo/.git")) {
    $previousSmudge = $env:GIT_LFS_SKIP_SMUDGE
    try {
        $env:GIT_LFS_SKIP_SMUDGE = '1'
        git clone --no-checkout --single-branch --branch pusht-human546 https://github.com/Cotomi1/ACT_simple.git $humanRepo
        if ($LASTEXITCODE -ne 0) { throw '人工分支获取失败' }
        git -C $humanRepo checkout --detach $humanRef
        if ($LASTEXITCODE -ne 0) { throw '人工分支提交检出失败' }
    } finally {
        $env:GIT_LFS_SKIP_SMUDGE = $previousSmudge
    }
}
if ((git -C $humanRepo rev-parse HEAD) -ne $humanRef) { throw '请把 $humanRepo 指向已核对的人工分支提交' }

$external = Join-Path $repo 'Push T/data/training/all_sources_yueduduo'
$human = Join-Path $humanRepo "$humanRel/data/human_only_verified_v2"
$humanRaw = Join-Path $humanRepo "$humanRel/data/human_only_verified_hdf5"
$init = Join-Path $humanRepo $ckptRel
$trainer = Join-Path $humanRepo "$humanRel/scripts/train_human.py"
$mixed = Join-Path $runRoot 'datasets/external522_human546'

git -C $repo lfs pull --include='Push T/data/training/all_sources_yueduduo/**,Push T/Panda-MuJoCo-PushT/examples/episode_000000.hdf5' --exclude=''
if ($LASTEXITCODE -ne 0) { throw '外部数据或仿真样例获取失败' }
git -C $humanRepo lfs pull --include="$humanRel/data/human_only_verified_v2/**,$humanRel/data/human_only_verified_hdf5/**,$ckptRel/model.safetensors" --exclude=''
if ($LASTEXITCODE -ne 0) { throw '人工数据或 60k 权重获取失败' }

$expectedHash = 'fb0697391683d0aaa267a187bfdca3d6c99c532c2994a18b9eb38823b1d00483'
if ((Get-FileHash -LiteralPath "$init/model.safetensors" -Algorithm SHA256).Hash -ne $expectedHash) {
    throw '人工 60k 权重哈希不匹配'
}
```

### 2. 合并并验收 1,068 条

运行现有转换器 `data.py --base-dataset`。它先复用 522 条外部 Parquet，再用 546 条已清洗的人工 HDF5 重渲染俯视观测、追加动作及元数据。新目录的 episode 和全局帧索引由 LeRobot 连续生成，超过 1,000 条后自动写入 `chunk-001`。人工原始目录在远程分支叫 `human_only_verified_hdf5`，仅包含已通过物理复放的 546 条。原人工 Parquet 单独用于 A 组。

```powershell
@'
import json
import sys
from pathlib import Path

external, human, raw = (Path(arg) for arg in sys.argv[1:])
for root, want in ((external, (522, 307782)), (human, (546, 279134))):
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    sources = json.loads((meta / "source_episodes.json").read_text(encoding="utf-8"))
    assert (info["codebase_version"], info["fps"], info["total_videos"]) == ("v2.1", 50, 0), root
    assert (info["total_episodes"], info["total_frames"]) == want, root
    assert len(sources) == want[0] and sum(row["frames"] for row in sources) == want[1], root
    files = sorted((root / "data").glob("chunk-*/episode_*.parquet"))
    assert len(files) == want[0], root
    for file in files:
        with file.open("rb") as stream:
            assert stream.read(4) == b"PAR1", f"Parquet 未下载完整: {file}"
    assert tuple(info["features"]["observation.images.overhead"]["shape"]) == (96, 96, 3), root
    assert info["features"]["observation.state"]["names"] == ["tip_x_m", "tip_y_m"], root
    assert info["features"]["action"]["names"] == ["target_x_m", "target_y_m"], root
files = sorted(raw.glob("episode_*.hdf5"))
assert {file.name for file in files} == {row["file"] for row in sources} and len(files) == 546
for file in files:
    with file.open("rb") as stream:
        assert stream.read(8) == b"\x89HDF\r\n\x1a\n", f"HDF5 未下载完整: {file}"
print("Inputs OK: 522 external + 546 verified human episodes.")
'@ | python -B - $external $human $humanRaw
if ($LASTEXITCODE -ne 0) { throw '源数据未通过验收' }

if (-not (Test-Path -LiteralPath $mixed)) {
    python "Push T/scripts/data.py" --base-dataset $external --raw-dir $humanRaw --output $mixed --fps 50
    if ($LASTEXITCODE -ne 0) { throw '混合数据导出失败' }
}
```

确认输出的 **帧数是 586,916**，并抽查人工动作与已经发布的 Parquet 逐帧一致。以下包含跨分块边界的第 999、1000 个 episode。复用已有混合集时，也执行这一段。

```powershell
@'
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

mixed, human, external = (Path(arg) for arg in sys.argv[1:])
def meta(root, name):
    return json.loads((root / "meta" / name).read_text(encoding="utf-8"))

info = meta(mixed, "info.json")
sources = meta(mixed, "source_episodes.json")
human_sources = meta(human, "source_episodes.json")
human_info = meta(human, "info.json")
assert (info["total_episodes"], info["total_frames"], info["fps"], info["total_chunks"]) == (1068, 586916, 50, 2)
assert len(sources) == 1068 and sources[:522] == meta(external, "source_episodes.json")
assert sorted((row["file"], row["frames"]) for row in sources[522:]) == \
       sorted((row["file"], row["frames"]) for row in human_sources)
assert len(list((mixed / "data").glob("chunk-*/episode_*.parquet"))) == 1068

human_index = {row["file"]: ep for ep, row in enumerate(human_sources)}
columns = ["observation.state", "action"]
for ep in (522, 999, 1000, 1067):
    original_ep = human_index[sources[ep]["file"]]
    new_path = mixed / info["data_path"].format(
        episode_chunk=ep // info["chunks_size"], episode_index=ep)
    old_path = human / human_info["data_path"].format(
        episode_chunk=original_ep // human_info["chunks_size"], episode_index=original_ep)
    new = pq.read_table(new_path, columns=columns + ["episode_index", "index", "frame_index"])
    old = pq.read_table(old_path, columns=columns)
    assert new.num_rows == old.num_rows == sources[ep]["frames"]
    for key in columns:
        assert np.array_equal(new[key].to_pylist(), old[key].to_pylist()), (ep, key)
    first = sum(row["frames"] for row in sources[:ep])
    assert new["episode_index"].to_pylist() == [ep] * new.num_rows
    assert new["index"].to_pylist() == list(range(first, first + new.num_rows))
    assert new["frame_index"].to_pylist() == list(range(new.num_rows))
print("Mixed dataset OK: 1068 episodes, 586916 frames, 50 Hz, 2 chunks.")
'@ | python -B - $mixed $human $external
if ($LASTEXITCODE -ne 0) { throw '混合数据未通过验收' }
```

### 3. 在 5090 上训练

两组统一使用人工分支的 `train_human.py`。它按 `info.json` 读取多分块数据，能处理这批已经验证过的人类示范。旧 `main` 的 `train.py` 对人工 Parquet 清单中的 `new_recordings` 有历史过滤规则，因此本轮直接使用队友的新训练入口。先让快速读取器和官方读取器核对**图像、状态、60 步动作及尾部 padding**。

```powershell
foreach ($dataset in @($human, $mixed)) {
    python $trainer --repo-root $repo --dataset $dataset --output "$runRoot/check_read" --chunk-size 60 --verify-fast-data
    if ($LASTEXITCODE -ne 0) { throw "训练读取器验收失败：$dataset" }
}

$settings = @('--repo-root', $repo, '--init-from', $init, '--device', 'cuda',
    '--steps', '10000', '--save-freq', '2500', '--batch-size', '32', '--seed', '1001',
    '--lr', '3e-6', '--lr-backbone', '3e-6', '--kl-weight', '10', '--dropout', '0.1', '--fast-data')

python $trainer @settings --dataset $mixed --output "$runRoot/B_mixed1068"
if ($LASTEXITCODE -ne 0) { throw '混合组训练失败' }
python $trainer @settings --dataset $human --output "$runRoot/A_human546"
if ($LASTEXITCODE -ne 0) { throw '人工对照组训练失败' }
```

训练日志里要能看到 B 组 **1,068 eps、586,916 frames**，A 组 **546 eps、279,134 frames**，两组都是 `chunk=60, bs=32, steps=10000`。若已有完整且配置一致的训练产物，直接进入评估。保存训练配置、日志和 `pretrained_model`。

### 4. 同机配对评估

开发集用队友已有的 `2201–2230`。先跑原始 60k，以及 A、B 的 **5,000 和 10,000 次更新**检查点。评估笔记中明确模型仍预测 60 步，实际执行 40 步并做 5 步余弦衔接。各组均以 **40 秒内覆盖率达到 90% 且持续 0.5 秒**计成功。

```powershell
$evalArgs = @('--device', 'cuda', '--fps', '50', '--steps', '2000', '--action-steps', '40',
    '--chunk-blend-steps', '5', '--chunk-blend-curve', 'cosine')
$dev = @('--seeds', '2201', '2230')
python "Push T/scripts/evaluate.py" --checkpoint $init @evalArgs @dev --output "$runRoot/eval/dev_U_60k"
if ($LASTEXITCODE -ne 0) { throw '60k 基准评估失败' }
foreach ($group in @('A_human546', 'B_mixed1068')) {
    foreach ($step in @('005000', '010000')) {
        $ckpt = "$runRoot/$group/checkpoints/$step/pretrained_model"
        python "Push T/scripts/evaluate.py" --checkpoint $ckpt @evalArgs @dev --output "$runRoot/eval/dev_$($group)_$step"
        if ($LASTEXITCODE -ne 0) { throw "开发评估失败：$group/$step" }
    }
}
```

按**成功数优先，打平看平均最终覆盖率**选出各组检查点。B 是否有价值同时看它与 **原 60k** 和 **A 组等预算微调**的逐种子得失。希望 B 在大角度和工作区边缘救回部分回合，并保住原成功局。重点记录首次持续接触、接触后把 T 推远、85%–90% 提前停住、达标后推出，以及换块后前 6 步真实推头折返。成功数降低时，把失败归因和模型配置写进结果，保留纯人工 60k 作为候选。

候选锁定后，核对已有记录，预留 **`3801–3900`** 作为一批尚未参与选型的 **100 局**。已使用过该段时，先另锁定一段新种子。`3501–3600` 已用于旧模型诊断，`3601–3650` 是队友拟用的后续盲测段。三组在同一台机器、同一批种子和同一配置下评估。下面的两个检查点路径由开发集结果填入。

```powershell
$bestA = "$runRoot/A_human546/checkpoints/005000/pretrained_model" # 改成 A 组开发集入选检查点
$bestB = "$runRoot/B_mixed1068/checkpoints/005000/pretrained_model" # 改成 B 组开发集入选检查点
$blind = @('--seeds', '3801', '3900')
foreach ($group in @(@{name='U_60k'; path=$init}, @{name='A_human'; path=$bestA}, @{name='B_mixed'; path=$bestB})) {
    python "Push T/scripts/evaluate.py" --checkpoint $group.path @evalArgs @blind --output "$runRoot/eval/blind_$($group.name)"
    if ($LASTEXITCODE -ne 0) { throw "独立评估失败：$($group.name)" }
}
```

训练机 Codex 回传**数据验收输出、实际命令、代码提交与模型哈希、各检查点 `results.csv`、逐种子救回和丢失**。各组报告成功数、Wilson 95% 区间和平均最终覆盖率。**70/100** 是项目目标，混合训练是否带来提升要看同一批种子上 B 对 U、B 对 A 的配对差异。保留代表局的 `traces/seed_*.csv`，用实际折返、接触和到位停稳解释差异。[原 60k 失败类型](https://github.com/Cotomi1/ACT_simple/blob/8fa6256856bf24825478c0c9ba67569129d94309/Push%20T/human_only_546/reports/trace_diagnostics/blind_3501_3550_round1_s60000_exec40_cosine5.md)

## 历史方案｜522 条纯外部数据

以下保留原命令供复现。本轮混合数据按上面的配置训练。

原方案用 **522 条外部示范、307,782 帧**从头建立 ACT 基线。旧 75k、预测 100／执行 40、硬切换在 `3201–3250` 成功 **28/50（56%）**。[522 条基线命令](PUSH%20T如何训练的.md#当前训练入口)

### 当时的完成情况

| 已完成项目 | 结果 | 对下一轮的影响 |
| --- | --- | --- |
| 实验 C，旧数据 B 组权重 | RTX 5090 D v2，六组固定窗口指数 `0.01` 共 180 局。执行 20／35／40 时，预测 60 为 **4／5／5 局成功**，预测 80 均为 **0/30**。同权重、执行 35 的 5 步余弦两组均为 **15/30**。 | 此实验已结项。旧逐步集成沿用历史记录，最新一轮重跑的是六组固定窗口。 |
| 阶段 0，同一 60 步零更新权重 | 四组 120 局。硬切换 **12/30**，5 步余弦 **12/30**，指数 `0.01` **6/30**，指数加渐入渐出 **5/30**。渐变使到期目标位移 P95 **56.1 → 5.1 mm**，实际推头二阶差分 P95 **2.34 → 1.61 mm**。 | 到期跳变可压低，成功未随之增加。原指数和渐变指数各有 20 局在持续接触后仍未达到 90% 峰值覆盖。后续先比较硬切换与 5 步余弦，再验证转向和对齐所需的观测。 |

最新提交 `2ca0f94` 提供汇总、代表种子和训练机产物目录。实际逐局轨迹保存在训练机。公开提交中的 4060 零更新结果与 5090 D v2 微调结果使用不同设备和权重。它们的 60/35 指数组都曾是 5/30，成功布局完全不同，不能用相同的成功数判断微调的作用。[最新训练报告](Push-T-训练过程与结果.md)

### 当时的实验计划

| 顺序 | 配置 | 验收与依赖 |
| --- | --- | --- |
| **1 · 新基线** | 522 条、50 Hz、预测 100、batch 32，从头训练 **100k**，每 **10k** 保存。70k／80k／90k／100k 用执行 40 硬切换评估。 | 用 `3401–3460` 与原 75k／100/40 硬切换配对，先按成功数选阶段 1 权重。 |
| **2A · 零微调** | 从新基线初始化预测 **60／80／100**，各测执行 **10／20／35／40**，统一硬切换。 | `3401–3430` 上 **12 组 × 30 局**，先看执行 35／40。固定执行窗口比较预测长度，固定权重比较执行窗口。 |
| **2B · 等预算微调** | 三种预测长度均用新优化器、同一 522 条、batch 32 各微调 **2,500 步**。各执行窗口对照硬切换与 **5 步余弦**。每种权重留一组原版逐步集成 `0.01`。 | 先跑 35／40 的固定窗口组。完整矩阵为 **24 个固定窗口组 + 3 个逐步组**。先用 `3401–3430`，选定要保留的对照后在 `3431–3460` 复核。 |
| **2C · 单系数推理** | 用 2B 的 **60 步**权重、执行 **35**，比较 **固定窗口指数 `-1`**、原 `0.01`、硬切换。 | `3401–3430`。只新增 `-1` 一个系数，硬切换可复用 2B 的对应结果。 |
| **3 · 观测消融** | 同样的 522 条、50 Hz，固定预测时长、规划间隔和交接方式。比较原俯视+XY、加推头速度、加仿真 T 位姿与速度。 | 先实现观测和标签接口。以持续接触后的平移误差、角度误差和成功数判断。新特征先看 60k，入选后以同预算 100k 复核。 |
| **4 · 帧率消融** | 底层控制保持 50 Hz、MuJoCo 物理 500 Hz。ACT 动作帧率 **50／25 Hz**，预测都为 **2 秒**，重规划间隔都取 **0.4／0.8 秒**。 | 需要生成与训练 25 Hz 对应版本，同一批布局配对。50 Hz 的预测／执行为 100／20 或 40，25 Hz 为 50／10 或 20。 |
| **5 · 独立盲测** | 锁定候选后，用 `3501–3600` 与原 75k／100/40 硬切换同设备配对，各 **100 局**。 | 验收线 **≥70/100**，记录 Wilson 95% 区间、逐种子救回和丢失，以及配对 McNemar 结果。 |

全部闭环评估沿用 40 秒时限，覆盖率达到 90% 并保持 0.5 秒计成功。阶段 0 与旧实验 C 的结果不用于替代新 522 条模型上的对照。[阶段依据与案例](Push-T-失败复盘与实验方案.md)

### 1. 启动 522 条基线

运行[基线训练与四个检查点评估命令](PUSH%20T如何训练的.md#当前训练入口)。确认训练使用 522 条、307,782 帧、50 Hz。阶段 1 使用 LeRobot 默认训练随机种子 1000。选出 100 步权重后，把下文 `$base` 设为它的 `pretrained_model` 目录。

旧 75k 对照可用以下命令在同一 CUDA 设备上补跑。把 `$old` 改成训练机上的实际旧权重目录。

```powershell
$old = 'D:/实际路径/075000/pretrained_model'
python "Push T/scripts/evaluate.py" --checkpoint $old --device cuda --fps 50 --action-steps 40 --seeds 3401 3460 --output "Push T/outputs/stage1_old75k_3401_3460"
```

### 2A. 零微调筛选

以下命令从仓库根目录执行。本段的变量供 2B 和 2C 使用。已有匹配的 checkpoint 或逐种子结果时，运行缺项即可。阶段 1 的新 100/40 可以取其 `3401–3430` 子集作对照。

```powershell
$base = 'Push T/outputs/act_external522_b32_100k/checkpoints/实际入选步数/pretrained_model'
$root = 'Push T/outputs/stage2_external522'
$data = 'Push T/data/training/all_sources_yueduduo'
$init = @{ 60 = "$root/init_pred60"; 80 = "$root/init_pred80"; 100 = $base }
$lengths = @(60,80,100)
$windows = @(35,40,10,20)

foreach ($pred in @(60,80)) {
    python "Push T/scripts/resize_act_chunk.py" --checkpoint $base --chunk-size $pred --action-steps 40 --output $init[$pred]
}
foreach ($exec in $windows) {
    foreach ($pred in $lengths) {
        if ($pred -eq 100 -and $exec -eq 40) { continue } # 复用阶段 1 的配对结果
        python "Push T/scripts/evaluate.py" --checkpoint $init[$pred] --device cuda --fps 50 --action-steps $exec --seeds 3401 3430 --output "$root/2a_pred${pred}_exec${exec}_hard"
    }
}
```

### 2B. 各微调 2,500 步，再比较交接

三份训练均走 `--init-from`。一组的 2,500 是新优化器更新数，模型保存目录为 `checkpoints/002500/pretrained_model`。两个固定窗口方式均使用 50 Hz，同组只改变交接参数。

```powershell
$trained = @{}
foreach ($pred in $lengths) {
    $run = "$root/2b_train_pred$pred"
    python "Push T/scripts/train.py" --dataset $data --init-from $init[$pred] --output $run --steps 2500 --save-freq 2500 --batch-size 32 --device cuda
    $trained[$pred] = "$run/checkpoints/002500/pretrained_model"
}
foreach ($exec in $windows) {
    foreach ($pred in $lengths) {
        $common = @('--checkpoint', $trained[$pred], '--device', 'cuda', '--fps', '50', '--action-steps', $exec, '--seeds', '3401', '3430')
        python "Push T/scripts/evaluate.py" @common --output "$root/2b_pred${pred}_exec${exec}_hard"
        python "Push T/scripts/evaluate.py" @common --chunk-blend-steps 5 --chunk-blend-curve cosine --output "$root/2b_pred${pred}_exec${exec}_cos5"
    }
}
foreach ($pred in $lengths) {
    python "Push T/scripts/evaluate.py" --checkpoint $trained[$pred] --device cuda --fps 50 --action-steps 1 --temporal-ensemble-coeff 0.01 --seeds 3401 3430 --output "$root/2b_pred${pred}_stepwise001"
}
```

看固定执行窗口下不同预测长度的配对得失。比较硬切换与余弦时，固定同一权重、预测长度和重规划间隔。逐步组记录推理耗时 P50／P95。如果需要单独区分每步重预测与集成的影响，追加同一权重的 `--action-steps 1` 无融合参照。

### 2C. 只试固定窗口系数 -1

采用 2B 的 60 步模型和 35 步执行窗口。两块重叠时，`-1` 给新块约 73.1% 的权重，旧 `0.01` 给新块约 49.8%。观察更偏向新预测后，T 转向时纠偏是否改善。渐入渐出已在阶段 0 验证了边界平滑，这一轮只改变指数系数。

```powershell
$common = @('--checkpoint', $trained[60], '--device', 'cuda', '--fps', '50',
    '--action-steps', '35', '--seeds', '3401', '3430')
python "Push T/scripts/evaluate.py" @common --chunk-ensemble-coeff=-1 --output "$root/2c_pred60_exec35_exp_neg1"
python "Push T/scripts/evaluate.py" @common --chunk-ensemble-coeff=0.01 --output "$root/2c_pred60_exec35_exp_001"
```

硬切换复用 `2b_pred60_exec35_hard`。先看逐局成败和最终覆盖率，再对比换块与到期跳变、推头折返、稳定接触时间，以及接触后 T 块的位置和角度误差。以同批布局的成功数优先选择，最终覆盖率和失败阶段用于比较表现接近的组。

### 当时的训练机 Codex 交付要求

1. 先找训练机已有权重、日志和逐步轨迹。用 Git 提交、数据清单、场景、权重哈希、使用的 CUDA 设备、执行参数和种子核对能否复用。保留分组目录与原始结果，补跑缺失的组或种子。
2. 阶段 1 交付训练日志、70k／80k／90k／100k 和旧 75k 的逐局结果。阶段 2 交付每组 `results.csv`、`traces/`、完整命令和配置表。迁移或新输入实验同时保存归一化统计和训练随机种子。
3. 按成功数选方案，并报告最终覆盖率、接触后失败、换块／到期跳变和实际推头折返。每个重要对照给出救回和丢失的种子。若进入观测消融，优先查看已持续接触但角度没有收敛的案例。
4. 阶段 3 和 4 的输入与数据转换先实现并验证，再做正式对照。阶段 5 的种子只在候选锁定后使用，最终回传逐局结果和分析。

