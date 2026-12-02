# 文档地图

**只看一份的话：** 根目录 [`../README.md`](../README.md)（历史脉络 + 方法 + 对比 + 复现）。
**只要数字的话：** [`results/RESULT_LEDGER.md`](results/RESULT_LEDGER.md)（唯一底账）。

## 正式文档（结论以此为准）

| # | 文件 | 管什么 |
|---|---|---|
| 1 | [`../README.md`](../README.md) | 项目入口。六阶段历史脉络、四块方法积木、基线对比、物理上限、负面线路、协议、复现、结构、踩坑 |
| 2 | [`results/RESULT_LEDGER.md`](results/RESULT_LEDGER.md) | **结果总账**。远程 48G 机 156 份 `eval.json` 的全部实测读数，按实验族分组 |
| 3 | [`results/all_evals.csv`](results/all_evals.csv) | 同上，机器可读（`n` 列 = 评测对数，筛 `n==100` 得全量表） |
| 4 | [`INFRA.md`](INFRA.md) | **算力总表**。MFU（统一 fwd+bwd 口径）、显存/batch/形状解析式、数据管线、评估耗时账、远程排程规则 |
| 5 | [`baseline/README.md`](baseline/README.md) | 基线目录：我们用官方原码重训了哪些臂，读数与配方 |
| 6 | [`baseline/SURVEY.md`](baseline/SURVEY.md) | 2021–2026 真实超分方法全景（>40 个），复现 vs 引用的取舍 |
| 7 | [`../exp/FINAL_REPORT.md`](../exp/FINAL_REPORT.md) | 逐次实验编年史（106 次 run 的假设/配置/结论），附 A–F 附录 |
| 8 | [`../exp/METRIC_SUITE_AND_DCP.md`](../exp/METRIC_SUITE_AND_DCP.md) | 八维评测体系 + WD-DCP 的完整推导与证明 |
| 9 | [`../exp/DCP_RESULTS.md`](../exp/DCP_RESULTS.md) | DCP 步长/核参扫描专报 |
| 10 | [`../exp/RELATED_WORK_AND_UPPER_BOUND.md`](../exp/RELATED_WORK_AND_UPPER_BOUND.md) | 相关工作引用 + 三墙上限的测量方法 |
| 11 | [`PLAN_OPTICS.md`](PLAN_OPTICS.md) | 光学先验与可控生成：三个 P0 修复、D0→D3 标定阶梯、三层掩码。**含负面结论**：本数据的 PSF 场依赖不可辨识 |
| 12 | [`results/S3_OPTICS_RESULTS.md`](results/S3_OPTICS_RESULTS.md) | S3 消融实测：R0 闸门、C1/C2 配对检验、S1/S2 诊断。**含负面结论**：C1 零效应、C2 不显著 |
| 13 | [`PLAN_PERCEPTUAL.md`](PLAN_PERCEPTUAL.md) | 感知优先的下一阶段：E0 几何诊断（阳性）、E1a 跨种子（C1 撤回）、MANIQA 降级、固定保真预算验收 |
| 14 | [`results/A0_SPECTRAL.md`](results/A0_SPECTRAL.md) | A0 频谱诊断：缺口集中在最高倍频程与**纹理区**，平坦区高频是噪声（应删）→ 门控有经验依据 |
| 15 | [`results/A05_WAVELET.md`](results/A05_WAVELET.md) | A0.5 强制对照：**一个标量拿到 MUSIQ +1.09**（目标本是 +1.0）而 texHH 相关不动 → MUSIQ 不能当判据 |
| 16 | [`results/A1A2_TEACHER.md`](results/A1A2_TEACHER.md) | A1/A2：RealESRGAN 实测与逐 patch oracle。**结论：oracle 仅 +0.069 dB / 3.9% patch → 不训 Refiner**；DISTS 收益真实但来自统计匹配非内容 |

## 汇报材料

| 文件 | 说明 |
|---|---|
| [`slides_new/`](slides_new/) | **现行 13 页汇报**（`RealSR_真实超分_论文汇报.pptx` / `.pdf`）。源文件是 `slides/NN.slide`（slidep DSL），`rebuild.py` 全量重建 |
| [`slides_new/DESIGN.md`](slides_new/DESIGN.md) · [`STORY.md`](slides_new/STORY.md) | 设计约束与叙事结构 |
| [`figs/`](figs/) | 论文级配图（results / ablation / ceiling / tradeoff） |
| [`archive_slidev/`](archive_slidev/) | 旧版 Slidev 幻灯片（14 页，已被 `slides_new` 取代，留作历史） |

## 归档

| 位置 | 内容 |
|---|---|
| [`../exp/archive/`](../exp/archive/README.md) | 27 份阶段文档（SwinIR / 扩散 / Mamba / 小波各期），带分类索引 |
| [`results/logs/`](results/logs/) | 远程机器日志归档：58 份训练/评估日志 + 各臂 `args.json` |

`exp/archive/` 里的文档**不作为结论来源**，但它们记录了失败时的判断，
写论文的 related-work 和复盘时最有用。

## 工具与复现

| 文件 | 用途 |
|---|---|
| [`results/collect_evals.py`](results/collect_evals.py) | 从 `.tmp_remote/` 重新生成 `all_evals.csv` |
| `bench_mfu.py` / `bench_mfu2.py` / `bench_mamba.py` | MFU 实测（fwd+bwd, `FlopCounterMode`）/ Mamba 双后端 |
| [`../diffusion/oracle.py`](../diffusion/oracle.py) | 免训练上限探测：`python -m diffusion.oracle --scale 2\|3\|4` |
| [`../diffusion/bench.py`](../diffusion/bench.py) | 单臂 ms/step、峰值显存（排计划前先跑） |
| [`../scripts/server/`](../scripts/server/) | 全部训练/评测流水线（tmux + 每臂 GPU 等待 + 幂等 `eval.json` 跳过） |
| [`../scripts/server/optics/`](../scripts/server/optics/) | S0–S3 光学标定与消融：checkpoint 审计、逐对诊断、阶梯标定、C1–C3 串行 |
| [`../diffusion/model_factory.py`](../diffusion/model_factory.py) | **唯一**模型重建入口。从 `ck["args"]` 反推结构，`strict=True`；评测/审计都走它 |
| [`../diffusion/oracle.py`](../diffusion/oracle.py) | 免训练上限探测：`python -m diffusion.oracle --scale 2\|3\|4` |
| [`../scripts/test_wd_dcp.py`](../scripts/test_wd_dcp.py) | WD-DCP 高频零损伤单测 |

## 约定

- **指标**：±0.05 dB、感知指标小幅波动 = 平手。SSIM / MUSIQ / MANIQA 与 PSNR 同权。
- **协议**：A-strict（100 对 / limited-range Y / uint8 / modcrop4 / shave 0 / tile 64 pad 16）。
  标签 B-128-512 / C-REdeg / D-blind 的数字**不得进 A-strict 表**。
- **参数量**：只认 `sum(p.numel() for p in net.parameters())`，不数 `state_dict`。
- **MFU**：只认 fwd+bwd 口径，见 `INFRA.md`。
- **一臂一卡**：一个 b64 stride-1 臂就能占满 4090，所有 campaign 串行。
