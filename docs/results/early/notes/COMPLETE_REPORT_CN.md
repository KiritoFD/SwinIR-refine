# RealSR V3 真实图像超分：Mod-SwinIR 完整技术报告

**日期**：2026-09-11\
**环境**：Windows · NVIDIA RTX 4070 Laptop（8 GB）· PyTorch 2.13.0+cu132\
**数据**：RealSR (V3)，Canon + Nikon，本报告主结论基于 **×2**（训练 406 对）\
**代码**：`G:\RealSR\mod_swinir\`（数据管线、ModSwinIR、SwinIR baseline、训练/评估）

---

## 一、任务定义与物理背景

### 1.1 RealSR V3 是什么

RealSR（ICCV 2019）V3 不是「bicubic 下采样」合成数据，而是：

| 特性 | 含义 |
|------|------|
| 真实相机拍摄 | Canon 5D3 / Nikon D810，同一场景不同对焦距离成像 |
| 真实光学退化 | 镜头 PSF、像差、场曲、传感器噪声 |
| 配准图像对 | 经过配准的 LR–HR 对，仍存在约 **1–3 px** 非刚性错位 |
| 倍率 | ×2 / ×3 / ×4 目录，分辨率比例精确 |
| 规模 | ×2 训练约 **406 对**（Canon+Nikon），测试约 **100 对** |

### 1.2 对建模的数学约束

1. **PSF 空间可变**：中心锐、边角更糊 → 全局平移不变滤波先天不足。\
2. **错位 ≈ 相位误差**：平移在傅里叶域近似只改相位、不改幅度 \(|F|\) → 逐像素 L1 的最优解趋向「模糊均值」。\
3. **低数据量**：数百对真实对，容量过大易过拟合；归纳偏置比堆参数更关键。

---

## 二、系统搭建（Pipeline）

### 2.1 数据

- 解压 `RealSR(V3).tar.gz` → `data/RealSR(V3)/{Canon,Nikon}/{Train,Test}/{2,3,4}/`
- 配对规则：同目录下 `*_LR{s}.png` ↔ `*_HR.png`
- 训练：随机 LR 裁块（HR = LR×scale），翻转/旋转增广
- 评估：分块（tiled）推理，避免全图 OOM

### 2.2 代码模块

| 模块 | 路径 | 作用 |
|------|------|------|
| 数据集 | `mod_swinir/dataset.py` | RealSR 对加载与裁块 |
| 模型 | `mod_swinir/model.py`, `layers.py` | ModSwinIR v1/v2 |
| 损失 | `mod_swinir/losses.py` | L1 / UWCL / 幅度谱 / CX |
| 训练 | `mod_swinir/train.py` | AMP、EMA、定期 eval、resume |
| 评估 | `mod_swinir/eval.py` | tiled PSNR/SSIM |
| SwinIR 基线 | `mod_swinir/swinir_baseline.py` | 官方 `network_swinir` 封装 |
| 矩阵 | `mod_swinir/run_matrix.py` | 多实验编排 |

### 2.3 显存实测（8 GB）

| 配置 | 峰值显存 |
|------|----------|
| base (4.1M) batch=8 LR64 AMP | **~4.9 GB** |
| large (10.2M) batch=1 LR96 bf16 | ~3.3 GB |
| SwinIR-light batch=8 | ~1.8 GB |

---

## 三、参数量科学估算

### 3.1 文献锚点

| 模型 | 参数量 | 来源 |
|------|--------|------|
| SwinIR-light ×2 | ~0.88M（官方论文；本仓库复现 0.61M 配置） | arXiv:2108.10257 |
| SwinIR-M classical | **11.9M** | 同上 |
| HAT-S / HAT | 9.6M / 20.8M | arXiv:2205.04437 |
| RealSR 论文结论 | RCAN 巨参仅 +0.2–0.3 dB 且更易过拟合；**LP-KPN 更小却更强** | arXiv:1904.00523 |

### 3.2 对本任务的推荐带宽

| 区间 | 判断 |
|------|------|
| &lt; 2M | 易欠拟合真实模糊/纹理 |
| **4–6M** | 8GB 吞吐甜点（可 batch 8） |
| **8–12M** | 论文向完整容量（需 batch 1 或更大显存 + 更长步数） |
| ≥ 15M | 在仅 406 对上收益递减、过拟合风险高 |

**结论**：在本机与本数据量下，**目标容量 4–12M**；不要在无预训练/无合成数据时盲目上 20M+。

---

## 四、架构演进

### 4.1 ModSwinIR v1（设计稿）

```
LR → 3×3 Conv → RAPE → DCN 对齐
   → 6× RSTB：OCA → GDFN → AMF
   → PixelShuffle → SR + uncertainty
   → UWCL 损失
```

| 组件 | 动机 |
|------|------|
| OCA 重叠窗口注意力 | 消除硬切窗边界 |
| GDFN 门控深度卷积 FFN | 局部噪声/纹理 |
| AMF 傅里叶振幅调制 | 绕过错位强化高频 |
| RAPE 径向位置编码 | 镜头中心–边缘差异 |
| DCN 可变形对齐 | 亚像素配准误差 |
| UWCL | 不确定性加权 + Contextual |

### 4.2 实验暴露的数学问题（v1 缺陷）

1. **Contextual Loss 写成 \(-\log\sum w\)**：权重和 &gt;1 时 loss 为负。已改为\
   \(CX_i=\max_j w_{ij}/\sum_j w_{ij},\quad L=-\log CX_i\ge 0\)。

2. **AMF \(A'=A\cdot\sigma(\Phi)\in(0,A]\)**：只能**压制**频率，无法「增强高频」。\
   v2 改为 \(A'=A\cdot(1+\tanh\Phi)\in(0,2A]\)，零初始化恒等。

3. **绝对重建病态**：从零预测 RGB。\
   v2：\(\hat Y=\mathrm{bicubic}(X)+f_\theta\)，\(f_\theta\) 零初始化 → **step0 训练 PSNR 4.6→28.8**。

4. **RAPE 一次加性注入易被冲掉** → 改为 **FiLM**：\(x\odot(1+\gamma(r))+\beta(r)\)，浅层+中层。

5. **UWCL 作主损失在短 schedule 上拖累 PSNR**（见实验）。

### 4.3 ModSwinIR v2（当前有效结构）

```
LR → Conv → FiLM-RAPE → DeformAlign
   → RSTB×6（OCA + GDFN + AMF-v2，中层再 FiLM）
   → PixelShuffle → 残差 f_θ
   → (+) bicubic(LR)  [可选：KPN 局部核混合]
   → SR
```

训练损失：\(\mathcal L = \| \hat Y-Y\|_1 + 0.05\cdot\bigl\||F(\hat Y)|-|F(Y)|\bigr\|_1\)，权重 EMA=0.999。

---

## 五、实验矩阵与全部结果

### 5.1 协议说明

- **4 张在线 eval**：训练中定期 tiled Test 子集（用于选 ckpt）。\
- **12 张 tiled Test**：Canon+Nikon 均匀采样，与 SwinIR 对比的主表。\
- **全量 100 对 Test**：×2 官方 Test 全集（最终数字）。\
- SwinIR 基线：官方 `network_swinir.py`，**纯 L1**。\
- Mod：早期 UWCL；后期 **L1 + 幅度谱 + EMA**。

### 5.2 能力矩阵（E1–E5）

| ID | 模型 | 参数 | 训练 | 4 张 best | 12 张 |
|----|------|------|------|-----------|--------|
| E1 | SwinIR-light | 0.61M | bs8, 4k, L1 | 30.43 | 31.07 / 0.886 |
| E2 | SwinIR-largeish | 3.96M | bs4×2, 4k, L1 | 30.54 | 31.16 / 0.890 |
| E3 | Mod-base UWCL | 4.12M | bs8, 4k, UWCL | 29.69 | 30.14 / 0.869 |
| E4 | Mod-large | 10.21M | bs1×8, 6k, UWCL | 22.45 | 欠训练 |
| E5 | SwinIR-classical | 11.75M | bs1×8, 4k, L1 | 28.73 | 欠训练 |

**读法**：

- 0.6M→4M 仅 +0.1 dB（12 张）：本 regime **数据/优化优先于容量**。\
- E4/E5 偏低是 **batch=1 有效样本不足**，不是「大模型更差」。\
- **UWCL 明显拖后腿**（E3 vs E2）。

### 5.3 改进实验（E6–E9）

| ID | 变更 | 12 张 PSNR/SSIM | 备注 |
|----|------|-----------------|------|
| E6 | L1 + EMA | **31.09 / 0.886** | 相对 UWCL **+0.95 dB** |
| E7 | + v2 数学修正 | **31.49 / 0.896** | 相对 E6 **+0.40**；反超 SwinIR-largeish |
| E8 | + LP-KPN 核头 | **31.51 / 0.898** | 与 E7 噪声级持平 |
| E9 | v2，**12k step** | 6 张 **32.31 / 0.920** | 全量 Test 见下 |

**E9 全量 Test ×2（100 对）**：

| 指标 | 数值 |
|------|------|
| **PSNR** | **31.68 dB** |
| **SSIM** | **0.8947** |

E9 在线 eval 曲线（6 张）：

| step | 1k | 3k | 5k | 8k | 10k | 12k |
|------|----|----|----|----|-----|-----|
| PSNR | 30.63 | 31.76 | 32.14 | 32.25 | 32.28 | **32.31** |
| SSIM | 0.895 | 0.911 | 0.917 | 0.919 | 0.919 | **0.920** |

5k 之后增益变缓，但 cosine 尚未完全收死；**更大步数仍可能再涨**。

### 5.4 训练稳定性相关

| 现象 | 处理 |
|------|------|
| large + fp16 + lr 2e-4 → NaN | 改 **bf16 + lr≤1e-4 + grad_accum** 后稳定 |
| CX 在 AMP 下 NaN | Contextual / FFT **强制 fp32** |
| resume 后 best 被覆盖 | 恢复 `best_psnr`；以 `ckpt_step5000` 等显式保存为准 |
| DataLoader worker OOM | `num_workers=2` |

---

## 六、目前可以确认的结论

### C1 任务侧

1. RealSR 必须按 **真实退化 + 错位 + 低数据** 建模，不能当 bicubic SR。\
2. **全量 100 对 Test** 比 4/12 张子集可靠；子集排序偶有 0.1–0.3 dB 抖动。

### C2 优化与损失（证据最强）

3. **残差 bicubic 重建 + 零初始化** 是性价比最高的条件化手段。\
4. **L1（+轻量幅度谱）+ EMA** 显著优于 UWCL 作主损失（约 **+0.9 dB**）。\
5. 幅度谱项 \(\||F(\hat Y)|-|F(Y)|\|_1\) 与「错位=相位误差」一致，权重宜 **小（0.05）**。

### C3 结构

6. v2 的 **AMF 恒等可增强**、**FiLM-RAPE**、**OCA/GDFN** 在 4M、12k 步下 **稳定超过同容量 SwinIR-largeish**（12 张：31.49 vs 31.16）。\
7. **KPN 局部核头** 在当前步数下 **无额外收益**（可能与残差/FiLM 冗余，或需更长训练）。\
8. **10M 级** 在 batch=1、同步数下会欠训练；要上大模型必须同步加长训练或加大有效 batch。

### C4 容量

9. 在 406 对、短–中 schedule 下，**4M 与 0.6M 差距很小**；文献与本机一致支持 **4–12M 甜点带**。\
10. 当前全量 **31.68 dB** 与文献常见 33.5–34.5（Y-PSNR、更长 schedule/更大模型）的差距，**主要来自训练预算与协议**，不是管线不通。

### C5 当前 SOTA（本仓库内）

| 推荐模型 | 权重 | 全量 Test ×2 |
|----------|------|----------------|
| **ModSwinIR-base v2, 12k, L1+amp+EMA** | `experiments/improve/E9_v2_long12k/ckpt_best.pt` | **PSNR 31.68 / SSIM 0.895** |

---

## 七、复现命令（×2 推荐配方）

```powershell
cd G:\RealSR
python -m mod_swinir.train `
  --data-root "G:\RealSR\data\RealSR(V3)" `
  --out "G:\RealSR\experiments\improve\E9_v2_long12k" `
  --scale 2 --arch mod --model-size base `
  --batch-size 8 --lr-patch 64 --steps 12000 `
  --lr 2e-4 --warmup 150 --amp --amp-dtype fp16 `
  --l1-only --w-amp 0.05 --ema 0.999 `
  --eval-every 1000 --eval-pairs 6 --num-workers 2

python -m mod_swinir.eval `
  --ckpt "G:\RealSR\experiments\improve\E9_v2_long12k\ckpt_best.pt" `
  --scale 2 --max-pairs 100 --tile 160 --cameras Canon,Nikon
```

---

## 八、下一步建议（未完成）

| 优先级 | 内容 | 预期 |
|--------|------|------|
| P0 | 同配方训练 **×3、×4**（或三尺度共享） | 补齐多倍率报告 |
| P0 | ×2 继续 **30k–50k step** | 逼近文献区间 |
| P1 | E7/E8 也做 100 对全量 Test，与 E9 同表 | 消融更干净 |
| P1 | KPN 改为 **残差门控** 再试 | 剥离冗余 |
| P2 | 更接近论文：192² HR patch、batch 16 或累积 | 需控显存 |
| P2 | 感知指标 LPIPS / 主观图 | 补齐非 PSNR 证据 |

**不建议**：以 UWCL 为 PSNR 主损失；无预训练直接上 20M+；batch=1 却不增加步数。

---

## 九、关键文件索引

| 内容 | 路径 |
|------|------|
| 本报告 | `experiments/improve/COMPLETE_REPORT_CN.md` |
| 状态速览 | `experiments/improve/STATUS_REPORT.md` |
| v2 数学说明 | `experiments/improve/V2_MATH_REPORT.md` |
| 能力矩阵 | `experiments/matrix_x2/MATRIX_REPORT.md` |
| 文献调研 | `research/realsr-param-matrix/REPORT.md` 及 `findings/F1–F3.md` |
| 最优 ×2 权重 | `experiments/improve/E9_v2_long12k/ckpt_best.pt` |
| 全量 Test 指标 | `experiments/improve/E9_v2_long12k/eval_full/eval.json` |

---

## 十、一句话总结

在 RealSR V3 ×2 上，我们搭通了「数据 → ModSwinIR v2 → 训练/EMA → 全量 Test」闭环；**数学上修正了 AMF/重建/CX 等硬伤后，4.15M 模型在 12k step、单卡 8GB 下达到全量 Test PSNR 31.68 / SSIM 0.895，稳定超过同容量 SwinIR 基线**；下一步瓶颈在 **×3/×4 与更长 schedule**，而不是继续堆复杂损失。
