# 逐图核对：从一个画面到 24 个画面

[结果说明](../README.md)　/　样例　·　[分数与校验值](scores.csv)　·　[在线浏览原图](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs)　·　[下载 79 张 PNG](https://github.com/KiritoFD/SwinIR-refine/archive/refs/tags/wavesr-outputs.zip)

归档时逐张核对了留存的 HR 与 RealSR V3 ×2 测试图，24 对像素完全一致。用[原研究的亮度转换与 PSNR 实现](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-outputs/export/metrics.py)重算下列分数，单位为 dB。`scores.csv` 中 `file` 相对预测图包根目录，`sha256` 对应原始 PNG 字节。

| 画面 | WaveSR | DiT | Mamba | 读图提示 |
|:--|--:|--:|--:|:--|
| [Canon 045](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs/Canon/3/Canon_045) | **33.6006** | 32.3659 | 31.6120 | 首页招牌样例。另有[七种基线](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs/Canon/3/Canon_045/baselines)，其中 SRFormer 为 32.7904。 |
| [Canon 013](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs/Canon/1/Canon_013) | 32.3257 | 32.0989 | **32.3421** | Mamba 领先约 0.016 dB，差距很小。 |
| [Nikon 027](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs/Nikon/2/Nikon_027) | 31.4411 | 31.2809 | **31.5212** | Mamba 领先约 0.080 dB。 |

![同场景在七个基线和 WaveSR 上的细节](../../figures/comparison/published_baselines_visual_canon045.png)

**选样和推理差异**：Canon 13 个、Nikon 11 个画面，各有 WaveSR、DiT、Mamba 三张图，Canon 045 另有七个模型。按[现场导出脚本](https://github.com/KiritoFD/SwinIR-refine/tree/wavesr-outputs/export)，WaveSR 和七个重训基线开 TTA，DiT 与 Mamba 没开。展示图有意挑选差异明显的位置；表中分数按整幅图计算。不能从这些样例推算 100 对的胜率。
