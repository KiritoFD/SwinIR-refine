# WaveSR · 真实相机图像超分辨率

**RealSR V3 ×2　·　Canon + Nikon　·　单卡 RTX 4090　·　结题归档**

[结题报告 PDF](docs/report/WaveSR.pdf) · [在线阅读](docs/report/WaveSR.md) · [答辩幻灯片](docs/talk/slides.pdf) · [实验数据](docs/results/README.md) · [图册](docs/figures/README.md) · [源码与复现](source/README.md)

只有 390 对实拍训练图时，怎样把相机没拍清的纹理找回来？我们用一个多尺度 U-Net 在目标分辨率上预测残差，把注意力放在深层，用 Haar 小波单独约束高频。**18.67M 参数的 WaveSR 在官方 100 对测试图上达到 34.41 dB，SSIM-Y 为 0.9285**，使用八路自集成，不加投影。

[![Canon 045：招牌文字在 LR、DiT、Mamba、WaveSR 与实拍 HR 下的同位置放大图](docs/figures/comparison/wavesr_visual_best_canon045.png)](docs/results/samples/README.md)

*Canon 045 · 看招牌的细笔画和字间空隙。这是特意挑选的展示样例。另有[同一画面的七个重训基线](docs/figures/comparison/published_baselines_visual_canon045.png)和[包含反例的 24 个画面](docs/results/samples/README.md)。*

## 三个问题，三组对照

**1. 值得把计算花在哪一层？** 在早期 b64 对照中，把入口从步长 2 改成步长 1，PSNR-Y 从约 33.56 提到 34.11 dB。沿用步长 1，参数从 18.67M 增至 72.5M，只再提高约 0.05 dB。浅层卷积保留像素位置，深层注意力利用更大范围的上下文。[结构图](docs/figures/architecture/fig1_arch_backbone.png) · [算力实测](docs/research/INFRA.md)

**2. 高频应该交给另一张网络吗？** 回归结果在最高频段的功率只有真值的 43.6%。我们保留单路空间骨干，在训练时对两级 Haar 高频子带加权，并对四种像素偏移取平均。单路完整配方单次前向得到 34.31 dB，试过的双路拆频方案为 33.86 dB；两者的差距包含配方差异。[频谱诊断](docs/figures/diagnostics/diagnosis_probes.png) · [小波损失](docs/figures/architecture/fig_wavelet_loss_arch.png)

**3. 更高的 PSNR 是否总值得？** 对同一个 WaveSR 加低频一致性投影（WD-DCP），开启自集成时 PSNR-Y 提升 0.057 dB，MUSIQ 从 55.96 降到 55.44。投影参数曾在测试集上扫描，故单列为探索结果。[投影方法](docs/research/history/METRIC_SUITE_AND_DCP.md) · [指标取舍](docs/results/README.md)

## 官方测试结果

下表每行都用了 D4 八路自集成（TTA）。PSNR-Y 按 BT.601 有限范围亮度计算，全图不裁边；SSIM-Y 裁去 5 像素。两台相机各 50 对。

| 配置 | 参数量 | PSNR-Y ↑ | SSIM-Y ↑ | MUSIQ ↑ | 比较目的 |
|:--|--:|--:|--:|--:|:--|
| SwinIR-classical | 11.75M | 34.0241 | 0.9230 | 54.57 | 七个重训基线中 PSNR 最高，早停 |
| U-Net | 18.67M | 34.1664 | 0.9253 | 54.91 | 相同基础配方，从零训练 |
| **WaveSR** | **18.67M** | **34.4063** | **0.9285** | **55.96** | **主结果，含预训练，无投影** |
| WaveSR + WD-DCP | 18.67M | 34.4632 | 0.9284 | 55.44 | 低频投影扩展 |
| WaveSR-L + WD-DCP | 41.19M | 34.5419 | 0.9294 | 55.52 | 更大训练预算和不同条件输入 |

从零训练的 U-Net 比 SwinIR 高 **0.14 dB**。完整配方的差距为 **0.38 dB**，其中还包含预训练、损失和优化器的贡献。[配对统计原始输出](docs/results/logs/audit/audit_out.txt#L40-L48)记录，无投影 WaveSR 在 **100 张里有 87 张**的 PSNR-Y 高于 SwinIR。

[23 条同协议结果](docs/results/main_x2.csv) · [156 条原始汇总](docs/results/all_evals.csv) · [基线训练预算](docs/research/baseline/README.md) · [消融、负结果与跨尺度实验](docs/results/RESULT_LEDGER.md)

## 如何使用这份归档

| 想做什么 | 入口 |
|:--|:--|
| 五分钟看完研究 | [讲稿](docs/talk/script.md) · [14 页答辩版](docs/talk/slides.pptx) · [16 页视觉对比版](docs/talk/visual-comparison.pptx) |
| 查看论文和图表 | [报告与 LaTeX 源文件](docs/report/README.md) · [34 张图按主题浏览](docs/figures/README.md) |
| 追溯研究过程 | [实验编年史](docs/research/history/FINAL_REPORT.md) · [光学与感知复核](docs/research/README.md) · [早期 SwinIR 实验](docs/results/early/) |
| 下载研究产物 | [训练和评测源码](source/README.md) · [79 张原尺寸预测图](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs) · [22 份早期模型](https://github.com/KiritoFD/SwinIR-refine/tree/swinir-checkpoints) |

**归档范围**：`main` 收录结论、证据和离线研究源码包。完整研究树与网页展示工程分别固定在 [wavesr-research](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-research) 和 [wavesr-showcase](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-showcase)。原始 RealSR 数据需另备，最终 WaveSR / WaveSR-L 权重未随项目留存。所有入口见[文档树](docs/README.md)。

肖阳 · 谢志得 · 曲泽阳 · 房天乐　｜　[Apache-2.0](LICENSE)
