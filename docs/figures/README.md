# 研究图册

[文档树](../README.md)　/　图册

按主题收录 34 张 PNG。点击预览可看大图。报告制版使用的 14 张图另随 [LaTeX 源文件](../report/tex/) 保存。

| 主题 | 推荐图 | 说明 |
|:--|:--|:--|
| [实拍对比 · 4 张](comparison/) | [Canon 045](comparison/wavesr_visual_best_canon045.png) · [七种基线](comparison/published_baselines_visual_canon045.png) · [多场景局部](comparison/fig8_visual_comparison.png) | 整图分数与局部裁剪分开读；[完整 PNG 索引](../results/samples/README.md) |
| [架构 · 7 张](architecture/) | [骨干](architecture/fig1_arch_backbone.png) · [注意力位置](architecture/attention_receptive_field.png) · [Haar 损失](architecture/fig_wavelet_loss_arch.png) · [推理投影](architecture/fig_wddcp_infer.png) | 从空间残差重建到频域约束 |
| [物理诊断 · 6 张](diagnostics/) | [频谱与几何](diagnostics/fig6_spectral_geometry_diag.png) · [跨尺度](diagnostics/cross_scale.png) | 位移敏感度给出经验参考，不能用来证明上限 |
| [结果 · 6 张](evaluation/) | [分层对照](evaluation/ladder_and_ablation.png) · [感知与保真](evaluation/fig_pd_zoom.png) | 部分阶段图以投影结果为交付点，引用时对照[主表](../results/main_x2.csv) |
| [消融 · 6 张](ablation/) | [步长与宽度](ablation/inductive_bias_scaling.png) · [Mamba](ablation/mamba_out.png) · [负结果](ablation/negative_ledger.png) | 每项收益有自己的对照，不可直接相加 |
| [训练效率 · 5 张](efficiency/) | [损失曲线](efficiency/fig7_train_loss_curves.png) · [Roofline](efficiency/fig_roofline.png) · [吞吐](efficiency/hardware_alignment.png) | 训练吞吐与推理速度分开，MFU 取前向加反向口径 |

## 同一场景，换成七个重训基线

![Canon 045 的模型输出与实拍真值对比](comparison/published_baselines_visual_canon045.png)

## 训练和推理分别约束哪些频率？

![空间主干、Haar 高频损失和低频一致性投影](architecture/space_freq_wavelet.png)

## 结构改动与扩参的收益

![入口步长与扩大模型宽度的对比](ablation/inductive_bias_scaling.png)
