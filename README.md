# RealSR ×2 · 早期模型存档

[实验索引](checkpoints.csv) · [研究主页](https://github.com/KiritoFD/SwinIR-refine) · [早期实验记录](https://github.com/KiritoFD/SwinIR-refine/tree/main/docs/results/early)

这是 **SwinIR / Mod-SwinIR 探索阶段**的 22 个 `ckpt_best.pt` 推理快照。每个文件保留 `model` 的原始精度、`args`、`step` 及原有的描述字段，去掉优化器和混合精度训练状态。导出后已逐个比对张量。可用 `torch.load(path, map_location="cpu", weights_only=True)` 读取。索引中的 `best_psnr` 是当时训练脚本记录的选模值，不能当成官方全图 PSNR-Y。

目录按实验分为 `pilot`（试跑）、`matrix`（架构）、`ablation`（消融）、`E06-E09` 和 `E10-E15`（改进实验）。各次结构可能有差异，需结合当时的模型定义和配置使用。这批文件不包含 WaveSR / WaveSR-L 权重。
