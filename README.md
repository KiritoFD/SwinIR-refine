# WaveSR · 研究输出图

[回到研究主页](https://github.com/KiritoFD/SwinIR-refine) · [逐图 PSNR-Y 和 SHA-256](scores.csv) · [Canon 045](Canon/3/Canon_045/) · [同图七个重训基线](Canon/3/Canon_045/baselines/)

这里保存实拍 ×2 实验留下的 **79 张原分辨率预测 PNG**。24 个画面（Canon 13、Nikon 11）各有 WaveSR、DiT、Mamba 三张输出；Canon 045 另有七个基线。相机下按图号 001–020、021–040、041–050 分到 1、2、3 组。

`scores.csv` 由这些 PNG 与 RealSR V3 对应 HR 重算：BT.601 limited-range Y，uint8，PSNR 不裁边。`tta=1` 表示导出时用了 D4 自集成。WaveSR 使用无投影的 `p_shift4`，DiT 和 Mamba 没开 TTA。这批图只供检查局部细节，不能代替官方 100 对主表或 WaveSR 与 SwinIR 的逐图检验。

[导出脚本](export/) 是现场记录，依赖当时的评测环境、模型和数据。原始 LR/HR 不在此包中。
