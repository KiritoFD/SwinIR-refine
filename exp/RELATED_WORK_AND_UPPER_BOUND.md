# 相关工作与 RealSR 经验参考带

> **口径说明（2026-11）**：本文是 [`RealSR_实验报告.md`](../RealSR_实验报告.md) 第二章的扩展阅读，不维护另一套“冠军数字”。当前综合交付工作点为 Base-64 + 标准核 WD-DCP + TTA：**PSNR-Y 34.4632 / SSIM-Y 0.9284 / MUSIQ 55.44 / MANIQA 0.3470**。Scale-96 的 34.5419 dB 是跨预算、跨条件输入的更高读数参考，不是纯容量消融。

## 1. 相关工作与可比性边界

RealSR（Cai et al., ICCV 2019）通过 Canon 5D3 / Nikon D810 双焦实拍构造真实 LR/HR 配对。其退化同时包含非平稳模糊、传感器噪声和残余错位，因此跨论文数字不能直接横比。

本项目把方法放在三条相关线索中理解：

- **判别式真实超分**：LP-KPN、CDC，以及在本数据上重训的 EDSR/RCAN/RDN/SwinIR 等。可比结论只来自相同数据划分、预处理和推理协议的本地重训阶梯。
- **退化先验与预训练**：BSRGAN 等先验用于初始化；预训练收益必须与微调预算一起报告，不能把“使用预训练”与“从头训练”当作无条件可比。
- **生成式与感知质量**：flow/扩散方法可能提供更真实的纹理，但像素对齐、数据规模和推理成本都会影响 PSNR/MSE。我们的 flow 负面结果只否定当前 390 对规模、预算和实现下的具体配方。

**A-strict 主协议**：100 对官方测试集，BT.601 limited-range Y（16–235）、RGB uint8、`modcrop4`、PSNR 全图 `shave=0`、当前 SSIM 实现 `crop=5`、tile=64 / pad=16。`ssim_rgb` 是 RGB 三通道 SSIM 取均值后的灰度 SSIM，不是全通道联合 SSIM。外部论文若使用不同范围、裁边、子集或预训练设置，只能作为背景区间，不能逐点排名。

## 2. 同协议阶梯：当前能支持的结论

| 配置 | PSNR-Y | SSIM-Y | MUSIQ | MANIQA | 说明 |
|---|---:|---:|---:|---:|---|
| Bicubic | 31.7335 | 0.8876 | 39.40 | 0.2782 | 地板 |
| SwinIR-classical + TTA | 34.0241 | 0.9230 | 54.57 | 0.3387 | 官方基线阶梯中最佳单次基线 |
| `unet_ctrl` + TTA | 34.1664 | 0.9253 | 54.91 | 0.3415 | 同配方骨干对照 |
| Base-64 raw | 34.3096 | 0.9277 | 56.02 | 0.3534 | 预训练 + 小波 + Muon + Shift |
| Base-64 + TTA | 34.4063 | 0.9285 | 55.96 | 0.3533 | 显著性比较的工作点 |
| **Base-64 + 标准核 WD-DCP + TTA** | **34.4632** | **0.9284** | **55.44** | **0.3470** | **综合交付工作点** |
| Scale-96 + WD-DCP + TTA | 34.5419 | 0.9294 | 55.52 | 0.3482 | 更高预算与光学条件输入 |

Base-64 + TTA 相对 SwinIR-classical + TTA 的平均增益为 **+0.3821 dB**，100 对中 87 胜、0 负、无平局；符号检验 **p=1.3e-14**，配对 t=**+10.33**。最终 Base-64 配置对 SwinIR 的 **+0.4390 dB** 只有配对均值，不能沿用 87/100 或 p 值。Scale-96 相对最终 Base-64 的 **+0.0787 dB** 同样不能解释为纯容量收益。

## 3. 三墙诊断：解释误差量级，不宣称硬上界

确定性、免训练探针把测试真值的误差敏感性近似分解为：

\[
\mathrm{MSE}_{\mathrm{total}} pprox E_{\mathrm{null}} + E_{\mathrm{noise}} + E_{\mathrm{align}}.
\]

- `E_null`：LR 未携带高于其奈奎斯特频率的信息。×2 理想带限参考为 **40.65 dB**。
- `E_noise`：Donoho 小波 MAD 估计 `σ≈0.90/255`，对应噪底约 **49.05 dB**，不是绑定项。
- `E_align`：对 GT 施加亚像素傅里叶相移，测量 PSNR 对错位的敏感性。

| 模拟位移 | 0.2 px | 0.3 px | 0.5 px | 1.0 px |
|---|---:|---:|---:|---:|
| PSNR-Y | 41.11 | 37.69 | 33.41 | 27.94 |

将三项按相对 MSE 合成，得到给定假设下的参考带：

| 尺度 | 带限 + 噪声 | 再加入 0.3 px | 再加入 0.4 px | 当前最好实测 |
|---|---:|---:|---:|---:|
| ×2 | 40.1 dB | 35.7 dB | 34.4 dB | Base-64 34.46 dB |
| ×3 | 34.4 dB | 约 32.0 dB | — | 31.13 dB |
| ×4 | 31.2 dB | 约 29.5 dB | — | 29.51 dB |

**34.4–35.7 dB 是所设退化条件下的经验参考带，不是严格数学上界。** Base-64 落在该带内，只说明保真误差与所设配准/带宽量级一致；不能推出“剩余误差全部是物理不可约”，也不能证明继续改进模型、预处理或退化建模一定无效。一阶 MSE 相加忽略了交叉项与真实退化的非可辨识性，因此只能用于误差诊断和跨尺度对照。

## 4. 频谱与几何证据

A0 频谱诊断显示，中间倍频程能量比均不低于约 1.007，缺口集中在 `1/4–1/2` 倍频程，能量比仅 **0.436**；最佳全局线性增益 `a*=0.86<1`。这否定了“只要整体再锐一点就能解决”的简单诊断，但不排除其他非线性高频重建方式。

E0 几何诊断在校准估计器精度（RMSE≈0.018 px）后，测得 4×4 网格局部残差约 **0.23–0.28 px**，8×8 网格约 **0.47–0.48 px**。这支持局部、非平滑斑块残差的存在；局部插值仅改善约 10–14%，尚未证明稠密配准一定可解。

## 5. 感知—失真：不要把负面生成实验讲成完整理论验证

Blau & Michaeli 的感知—失真权衡说明 MSE 最优估计倾向条件均值/中位数，感知质量往往需要注入方差。本项目确实观察到 WD-DCP 提高 PSNR 时 MUSIQ/MANIQA 下降：

- Base-64 单次前向：PSNR 34.3096→34.3800，DISTS 0.1162→0.1135，NIQE 6.7289→6.6309；但 MUSIQ 56.02→55.51，MANIQA 0.3534→0.3472。
- 标准核 WD-DCP + TTA：PSNR 34.4632，NIQE 6.6719，MUSIQ 55.44，MANIQA 0.3470。raw→最终的多指标变化是 WD-DCP 与 TTA 的组合效果。

这些结果支持“存在可观测的保真—感知权衡”，但不构成 Blau–Michaeli 定理的完整实验验证。当前 latent/pixel flow 臂在 390 对规模下同时损失保真与感知分，说明本实现没有找到有效前沿；下一步应围绕对齐高频、数据规模和可控生成做小规模可检验实验，而不是直接宣称“只剩感知轴”。

## 6. 结论边界

1. 可支持：stride-1 骨干在同配方对照下有贡献；小波、Muon、Shift、TTA 与 WD-DCP 各自有可定位的对照证据；Base-64 在同协议阶梯中优于重训基线。
2. 不可支持：四指标全面碾压所有重训基线；WD-DCP 提升所有感知指标；Scale-96 的优势来自容量；34.4–35.7 dB 是硬上界；所有生成式路线都无效。
3. 下一步：×3/×4 完整配方与尺度自适应损失、多种子容量/机制消融、可追溯的感知评估，以及验证局部非平滑配准残差的 E1 类实验。

## 参考文献（背景）

1. Cai et al. *Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model.* ICCV 2019.
2. Wei et al. *Component Divide-and-Conquer for Real-World Image Super-Resolution.* ECCV 2020.
3. Liang et al. *SwinIR: Image Restoration Using Swin Transformer.* ICCV 2021 Workshop.
4. Zhou et al. *Updating the Evaluation of Super-Resolution.* CVPR 2021.
5. Baker & Kanade. *Limits on Super-Resolution and How to Break Them.* IEEE TPAMI 2002.
6. Robinson & Milanfar. *Fundamental Performance Limits in Image Registration.* IEEE TIP 2004.
7. Robinson & Milanfar. *Statistical Performance Analysis of Super-Resolution.* IEEE TIP 2006.
8. Chatterjee & Milanfar. *Is Denoising Dead?* IEEE TIP 2010.
9. Blau & Michaeli. *The Perception-Distortion Tradeoff.* CVPR 2018.
10. Blau & Michaeli. *Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff.* ICML 2019.
11. Donoho & Johnstone. *Ideal Spatial Adaptation by Wavelet Shrinkage.* Biometrika 1994.
