# E10 — 按数学主线实现的损失套件结果

## 实现（`mod_swinir/losses.py`）

1. **局部 patch 幅度谱** `patch_amplitude_spectrum_loss`\
   32×32 重叠块上 \(\||F_w(\hat y)|-|F_w(y)|\|_1\)，对应局部错位/空间可变退化。
2. **置信度加权高频** `confidence_hf_loss`\
   局部高通 NCC → \(c_i\in[0,1]\)（detach），\
   \(L=\sum c_i|HP(\hat y)-HP(y)|/\sum c_i\)。
3. **残差门控 KPN**（可选）\
   \(\hat y=\mathrm{bicubic}+\alpha\odot f_\theta\)，核只门控残差、不破坏恒等路径。

主损失：\(\mathcal L = \|·\|_1 + 0.05\,L_{amp}^{patch} + 0.25\,L_{hf}^{conf}\)，EMA=0.999。

## 训练

- base 4.15M，bs=8，LR64，AMP fp16，**15k steps**
- 输出：`experiments/improve/E10_realsr_loss_15k/`

## 结果对比（同协议）

| 模型 | steps | 6 张在线 | 12 张 Test |
|------|-------|----------|------------|
| E9 v2 L1+全图amp | 12k | 32.31 | （全量 100：31.68 / 0.895） |
| **E10 patch-amp+conf-HF** | **15k** | **32.48** | **31.94 / 0.907** |

相对 E9 同 12 张口径大约 **+0.4 dB / +0.01 SSIM**（与 E7 31.49 比约 +0.45）。

## 权重

`experiments/improve/E10_realsr_loss_15k/ckpt_best.pt`（step 13500）
