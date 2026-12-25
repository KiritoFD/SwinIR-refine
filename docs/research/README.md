# 研究记录与方法边界

[文档树](../README.md)　/　研究记录　·　[结题主表](../results/main_x2.csv)　·　[实验编年史](history/FINAL_REPORT.md)

## 从问题找证据

| 问题 | 实验留下的判断 | 原记录 |
|:--|:--|:--|
| 为什么从 SwinIR 转向像素回归？ | 早期 E11 为约 33.47 dB，像素 DiT 回归约 33.76 dB；当时的像素流匹配只有 26.79 dB。 | [早期 100 对评估](history/OFFICIAL_EVAL.md) · [早期实验表](history/RESULTS.md) · [实验总账](../results/RESULT_LEDGER.md) |
| 能否从相机误差算出绝对上限？ | 人为施加 0.3–0.4 像素位移可把分数压到约 34.4–35.7 dB。它描述对位移的敏感性，不能界定真实模型的最高分。 | [相关工作与经验参考带](history/RELATED_WORK_AND_UPPER_BOUND.md) · [频谱与几何探针](../figures/diagnostics/diagnosis_probes.png) |
| 为什么保留单个主干？ | 浅层保留目标网格上的局部邻域，深层聚合上下文。试过的拆频网络没有超过单路方案。 | [基线重训](baseline/README.md) · [文献调研](baseline/SURVEY.md) · [计算与显存](INFRA.md) |
| 低频投影带来了什么？ | 单次前向 PSNR 与全参考 DISTS 改善，无参考分数下降。扫描实验和标准核实验单独记账。 | [指标及小波投影推导](history/METRIC_SUITE_AND_DCP.md) · [早期 DCP 扫描](history/DCP_RESULTS.md) · [分配置判读](../results/README.md) |
| 哪些假设最后撤回了？ | 未稳定识别场依赖 PSF；可靠性掩码在三个种子上平均 −0.0067 dB，增益方向翻转。 | [光学标定](PLAN_OPTICS.md) · [感知与跨种子复核](PLAN_PERCEPTUAL.md) |

`history/` 保存当时的判断和命令，其中两份 DCP 文档来自研究提交 `fa57004`。计划中的待办反映实验进行时的状态。早期“最佳”只在对应阶段成立。

## 数据与划分

[dataset.csv](dataset.csv) 给出原始压缩包内 **3,130 个 PNG** 相对 `RealSR(V3)/` 的文件名、字节数和 SHA-256。数据来源：[Cai 等，ICCV 2019，RealSR](https://github.com/csjcai/RealSR#dataset)，请选择 **Version 3**（[Google Drive](https://drive.google.com/file/d/17ZMjo-zwFouxnm_aFM6CUHBwgRrLZqIM/view) · [百度网盘](https://pan.baidu.com/s/1dn4q-7E2_iJkNXx4MPdVng)，提取码 `2n93`）。本次归档核对的 `RealSR(V3).tar.gz` 为 3,955,657,064 字节，SHA-256：

```text
777dc7d8943ee72f5cf58e3dddc2b3df9e81ce053bfaee923fbb0c351a8e1d42
```

`x2_split_seed42` 按[研究版划分函数](https://github.com/KiritoFD/SwinIR-refine/blob/wavesr-research/diffusion/data.py)及训练脚本默认参数重建：先 Canon 后 Nikon，各自按 LR 文件名排序；用 Python `random.Random(42)` 洗牌 406 对训练图，前 16 对作验证，其余 390 对训练。官方测试 100 对另列。三个集合之间没有 SHA-256 完全相同的 ×2 文件。此列只供默认划分核对，其他种子或 ×3/×4 实验应按各自配置重建。

[光学小样](optics-smoke/)里的 `smoke3` 标定、6 对 Canon 训练图的位移和掩码用于检查管线，不能作为完整标定或官方测试的证据。
