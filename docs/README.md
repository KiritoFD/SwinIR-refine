# WaveSR 文档树

[项目首页](../README.md)　/　文档

| 分支 | 阅读入口 | 原始材料 |
|:--|:--|:--|
| [报告](report/README.md) | [12 页结题版](report/WaveSR.pdf) · [网页版](report/WaveSR.md) | [Word](report/WaveSR.docx) · [LaTeX](report/tex/main.tex) |
| [汇报](talk/README.md) | [答辩 PDF](talk/slides.pdf) · [五分钟讲稿](talk/script.md) | [答辩 PPTX](talk/slides.pptx) · [视觉对比 PPTX](talk/visual-comparison.pptx) |
| [实验结果](results/README.md) | [×2 主表](results/main_x2.csv) · [分阶段总账](results/RESULT_LEDGER.md) | [156 条汇总](results/all_evals.csv) · [早期逐图记录](results/early/official/) |
| [图册](figures/README.md) | [实拍对比](figures/comparison/) · [结构](figures/architecture/) · [消融](figures/ablation/) | [原尺寸输出和重算分数](results/samples/README.md) |
| [研究记录](research/README.md) | [基线](research/baseline/README.md) · [系统效率](research/INFRA.md) · [阶段复盘](research/history/FINAL_REPORT.md) | [数据文件清单](research/dataset.csv) · [配置快照](results/logs/) |
| [源码与复现](../source/README.md) | [研究源码包](../source/wavesr-research.zip) · [展示工程](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-showcase) | [预测图](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs) · [早期权重](https://github.com/KiritoFD/SwinIR-refine/tree/swinir-checkpoints) |

## 文件之间如何对应

```text
docs/
├── report/       定稿、编辑版和 tex/{methods,results} 两组制版图
├── talk/         演示文稿、PDF 与讲稿
├── results/      总账和 CSV
│   ├── samples/  24 个画面的分数、输出文件名与校验值
│   ├── logs/     DiT、潜空间和 U-Net 配置及历史榜单
│   └── early/    早期实验矩阵、训练曲线数据与官方评估记录
├── figures/      结构、实拍、诊断、指标、消融与效率
└── research/     数据清单、基线和研究过程
    ├── baseline/ 方法调研、重训协议与预算
    ├── history/  实验编年史、DCP 扫描与指标推导
    └── optics-smoke/  光学校准小样及掩码
```

原始 PDF、PPTX 和 DOCX 保留交付时的表述。引用前请看[结果说明与统计勘误](results/README.md)：区分无投影主结果、后处理扩展和跨预算参考。原稿中 87/100 对应的 p 值来自双侧符号检验。早期计划里的命令和机器路径对应当时的代码快照。

[归档文件 SHA-256](SHA256SUMS) 覆盖 `main` 中除清单自身以外的版本化文件；两个独立下载包在各自的 CSV 中列出逐文件校验值。
