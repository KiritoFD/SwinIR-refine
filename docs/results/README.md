# 结果与证据

[文档树](../README.md)　/　实验结果　·　[主表 CSV](main_x2.csv)　·　[全部评测 CSV](all_evals.csv)　·　[实验总账](RESULT_LEDGER.md)

## 先对齐推理方式

下列五行来自 `mech_best/p_shift4/`，后缀和 `all_evals.csv` 的 `experiment` 一一对应。全部为 RealSR V3 ×2 官方 100 对。`—` 表示原记录没有该指标。

| 记录后缀 | 推理方式 | PSNR-Y ↑ | SSIM-Y ↑ | DISTS ↓ | MUSIQ ↑ |
|:--|:--|--:|--:|--:|--:|
| `eval_raw_full100` | 单次，无投影 | 34.3096 | 0.9277 | 0.1162 | 56.02 |
| `eval_wddcp_full100` | 单次，标准核 WD-DCP | 34.3800 | 0.9277 | 0.1135 | 55.51 |
| `eval_iqa_tta` | **八路，无投影，主结果** | **34.4063** | **0.9285** | — | **55.96** |
| `eval_wddcp_tta_full100` | 八路，标准核 WD-DCP | 34.4632 | 0.9284 | 0.1138 | 55.44 |
| `eval_dcp_tta_eta012` | 八路，另一次 DCP 扫描 | 34.4696 | 0.9281 | — | 55.05 |

- **低频投影**：单次前向增加 0.0704 dB，DISTS 降低约 0.0027。八路自集成时增加 0.0569 dB，MUSIQ 降约 0.52。无投影八路那行缺少 DISTS，不能用单次前向的 0.1162 填入。标准核设置见[原始脚本](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/scripts/server/eval_champion_wddcp.sh)，与早期扫描分开。
- **跨预算参考**：`scale96_muon/eval_full_metrics_wddcp_tta` 为 34.5419 dB。参数量从 18.67M 到 41.19M，真实训练样本从 1.28M 到 2.88M，光学条件输入也有差异。
- **基线与统计**：`baselines_official/swinir_off/eval_iqa_tta` 为 34.0241 dB。用未舍入均值相减，正式结果领先 **0.3821 dB**；旧稿的 0.39 来自先取两位小数再相减。

### 87/100 和 p 值的勘误

[审计输出第 46 行](logs/audit/audit_out.txt#L46)记录 `TTA / OURS vs swinir_off`：100 对中 87 胜，平均 +0.3821 dB，`sign-p 1.3e-14`，`Wilcoxon z 7.78`。[统计脚本](logs/audit/audit_stats.sh#L50-L73)分开计算两者。原 PDF 将 **双侧符号检验**的 p 值误标为 Wilcoxon 的 p 值。按原脚本由胜数复算：

```python
from math import comb
print(2 * sum(comb(100, k) for k in range(14)) / 2**100)  # 1.31298e-14
```

保留下来的是统计输出与脚本，没有完整的主模型和 SwinIR 百图分数向量，不能重新计算秩统计量。上述胜数不适用于 WD-DCP 或 WaveSR-L。

## 数据文件怎么选

| 文件 | 包含什么 | 使用限制 |
|:--|:--|:--|
| [main_x2.csv](main_x2.csv) | 23 条：Bicubic 1 条，七个基线和 U-Net 各两条，WaveSR 4 条，WaveSR-L 2 条 | 只增补 `model,group,scale,tta,projection`，保留原数值与实验名。`group=main` 唯一。 |
| [all_evals.csv](all_evals.csv) | 156 条原始评测汇总；`n=100` 有 141 条，其余为 4、62、88 或 90 对 | 混合 ×2/×3/×4、子集和不同推理策略。只筛 `n=100` 仍会混入其他尺度。`steps` 不是训练步数。 |
| [实验总账](RESULT_LEDGER.md) | 按实验族记录消融、撤回的假设、跨尺度对比 | 部分读数来自阶段日志，早期“交付”称呼不等于结题主结果。 |
| [配置](logs/) | [DiT](logs/dit/)、[潜空间](logs/latent/)、[U-Net](logs/unet/) 共 17 份原始参数文件，另有[阶段榜单](logs/BENCHMARK_LEADERBOARD.md) | 按原运行目录给 `args.json` 命名，覆盖部分实验。 |
| [样例](samples/README.md) | 用 79 张模型输出重算逐图 PSNR-Y | 24 个选取的场景，有正例和反例，不用于主表。 |

## 早期 SwinIR 档案

[汇总 Markdown](early/official/OFFICIAL_FULL_SUMMARY.md) · [汇总 JSON](early/official/OFFICIAL_FULL_SUMMARY.json) · [模型索引](early/checkpoints.csv) · [推理权重下载](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/swinir-checkpoints.zip)

这些记录来自本地 `experiments/`，独立于上面的 156 条汇总。保留了 59 份 JSON、59 份 JSONL、9 份报告和一张批次 CSV。结构化数据中将非标准数值 `NaN` 等置为 `null`，并移除本机项目根路径。原实验名和训练配置仍可用于关联文件。

- [初期试验](early/pilot/) → [架构矩阵](early/matrix_x2/MATRIX_REPORT.md) → [损失消融](early/ablation_x2/ABLATION_REPORT.md) → [E6–E9](early/E01-E09/) → [E10–E15](early/E10-E15/) → [改进报告](early/notes/COMPLETE_REPORT_CN.md)。`train_log.jsonl` 可重画损失曲线，在线评估的 4/6/12 对分数不能替代官方全量评估。
- [9 月 14 日](early/official/batch_20260914/) 和 [9 月 15 日](early/official/batch_20260915/) 两个评测批次都保留。后者有 11 份逐图 JSONL，共 1,029 行。A2 尝试 100 对、有效 99 对，E7/E8 仅留 71/58 行；缺失项不补零。早期 E5 与后来的官方源码重训 SwinIR 不是同一次训练。
- [早期局部对比 1](early/notes/crops-1.png) · [局部对比 2](early/notes/crops-2.png)：对 54 张早期对比图固定取中心 192 × 192 像素，原尺寸排列。Pilot 只评测了 6 个画面，空位有标记。图中模型均为早期版本。
