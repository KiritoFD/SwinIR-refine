# 源码、结果包与复现

[项目首页](../README.md)　/　[文档树](../docs/README.md)　/　源码

## 选择版本

| Git 标签 | 用途 | 下载 |
|:--|:--|:--|
| [wavesr-research](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-research) · `fa57004` | 报告对应的研究版本，包含 U-Net、训练、全图评测、WD-DCP 测试与服务器脚本 | [精简源码包](wavesr-research.zip) · [完整快照](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/wavesr-research.zip) |
| [wavesr-showcase](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-showcase) · `2d056b5` | 归档前的完整项目，包含 Vite 展示页、汇报制作工程、更新的光学实验代码和历史资料 | [完整快照](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/wavesr-showcase.zip) |
| [wavesr-outputs](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs) · `c7f4596` | 79 张预测 PNG，附[逐图分数和 SHA-256](../docs/results/samples/scores.csv) | [约 161 MiB](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/wavesr-outputs.zip) |
| [swinir-checkpoints](https://github.com/KiritoFD/SwinIR-refine/tree/swinir-checkpoints) · `47a8e4c` | 22 个早期 SwinIR / Mod-SwinIR 的最佳推理快照，附[实验名和 SHA-256](../docs/results/early/checkpoints.csv) | [下载权重](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/swinir-checkpoints.zip) |

预测图和早期权重是独立的 Git 标签，按需下载。精简源码包从 `fa57004` 导出 `diffusion/`、`model/`、`models/`、`scripts/`、三份性能测量脚本和许可证，保留源码间的相对路径。需要查看完整的开发记录时，请使用上表的完整快照。

## 研究版：检查与运行

解压精简包后进入 `wavesr-research/`，或用下列命令取同一版本。基础环境见 [requirements.txt](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/requirements.txt)；部分感知指标还依赖 `pyiqa` 及其权重。训练资源和批大小见[硬件记录](../docs/research/INFRA.md)。

```bash
git clone --depth 1 --branch wavesr-research https://github.com/KiritoFD/SwinIR-refine.git WaveSR-code
cd WaveSR-code
python -m scripts.test_wd_dcp
```

投影测试用合成张量，无需数据集和模型权重。归档时用精简包执行通过，WD-DCP 的高频差异显示为 `0.000000`。这个检查只验证投影实现，不会重现 34.41 dB。

### 从数据到评测

1. 另行获取 [RealSR V3](../docs/research/README.md)，解压后应有 `data/RealSR(V3)/Canon/Test/2/` 等目录。[数据索引与划分](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/data.py)按文件名配对。
2. [U-Net](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/unet.py) · [Haar 实现](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/wavelet.py) · [像素训练](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/train_pixel.py) · [主配置脚本](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/scripts/server/run_mech_best.sh)。`p_shift4` 从 `b64_ft15k/ckpt_best.pt` 初始化；脚本里的缓存、预训练数据和服务器路径需要按自己的环境设置。
3. [全图评测](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/eval_official.py) · [指标实现](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/metrics.py)。下面的命令要求另有 `p_shift4` 模型文件。**本次归档未找到 WaveSR、WaveSR-L 或其预训练权重**，早期模型包不能替代它们。

```bash
python -m diffusion.eval_official --data-root 'data/RealSR(V3)' \
  --ckpt experiments/diffusion/mech_best/p_shift4/ckpt_best.pt \
  --mode pixel --objective reg --scale 2 --max-pairs 100 \
  --tile 64 --pad 16 --tile-batch 16 --tta --iqa --out eval/wavesr_tta
```

`--tta` 是布尔开关。去掉它即为单次前向。测试标准核投影时追加 `--dcp 1 --dcp-eta 0.12 --dcp-sigma 0.6 --dcp-decay 0.0`，并另设输出目录。[原始调用](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/scripts/server/eval_champion_wddcp.sh)与[结果表](../docs/results/README.md)可交叉核对。

## 展示版与历史记录

网页请使用 `wavesr-showcase` 快照，在其根目录执行 `bun install --frozen-lockfile` 和 `bun run dev`。此版已有[光学模块](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-showcase/diffusion/optics)和[汇报生成脚本](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-showcase/docs/authoring)，但已移除部分研究入口。更早的 [27 份阶段文档](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-research/exp/archive)和[原研究 README](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/README.md)可从研究标签阅读。
