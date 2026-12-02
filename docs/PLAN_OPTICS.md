# 光学先验与可控生成：实施方案与实现记录

> 对应外部方案 `WaveSR_DLSS5_光学先验与可控生成_实施方案.docx`。
> 本文是该方案的**落地版**：保留它的技术主张，补充我们代码库里的真实约束、
> 已经验证的读数、以及实施过程中被否掉的设计。
>
> 写作口径遵循项目约定：不写内部黑话、不贴命令行、不写营销句式，
> 数据优先于叙述，失败与成功同等记录。

## 0. 先看结论

方案的三条主张，在我们现有代码上有**两种是错的、一种是没被验证的**。先把这点写清楚，
后面才不会拿错误的先验去解释训练曲线。

| 主张 | 我们的实测 | 定性 |
|---|---|---|
| 前向算子建模能显著提升 PSNR | 数据对已高度对齐，PSF 宽度大但**场依赖不可辨识** | 不成立（见 §4.5） |
| 物理一致性损失（三层掩码）能加 0.08 dB | λ=0.05 时 `grad_ratio` 仅 0.072~0.115 | 未验证，需 S3 实测 |
| 代码层面有三个 P0 缺陷需先修 | 三个**全部存在且已修** | 成立（见 §2） |

真正可以落地的产出是 **§2 的三个 P0 修复**和 **§3 的一套可审计的光学标定工具**：
修完之后，任何一份历史 checkpoint 都能被严格重建、评测侧不再静默丢条件变量；
标定工具则给出「这套数据能不能支撑光学先验」这个问题的**可复现答案**，
答案恰好是「不能」，而这本身是应该写进论文的负面结果。

---

## 1. 方案要求的三件事，以及我们的解读

DLSS5 那条线的工作方式是：不让网络凭空学「糊→清」，而是显式构造物理前向算子
`A = 采样 ∘ 模糊 ∘ 抖动 ∘ 增益`，让网络在**已知成像链路**下反解。方案据此提出三件事：

1. **双焦观测模型**：LR 由 HR 经 `A_φ` 生成，网络只看 `(LR, φ)`，不看「LR 长什么样」。
2. **可靠性掩码**：区分「能靠物理约束校正的区域」和「信息已丢失、只能靠先验猜的区域」
   并分别监督。
3. **物理一致性损失**：把 `‖A(x̂) − LR‖` 加进训练目标，且用三层掩码剔除
   配准不良、饱和、无细节的像素。

这三件事的共同前提是：**`A_φ` 本身可信**。所以实施顺序必须是
「先证明 `A_φ` 可从数据中辨识」→「再用它做监督」。方案 §5 的 ablation 矩阵把
这一点排在 R0 之后、C1 之前，是对的；我们照办。

---

## 2. P0 缺陷：三个都真实存在，且都会静默污染数字

这部分是全部工作里**唯一无可争议的收益**，因为它修的是「结果不可信」而不是「结果不够好」。
三个缺陷的共同特征是：**不报错、不影响 loss 下降、只让最终数字偏一个说不清的常数**。

### 2.1 评测侧丢掉 `optical_cond`

`eval_official.py` 原先自己拼模型，构造 `build_unet(...)` 时**没有传 `optical_cond`**，
而训练侧的 `--optical-cond` 会把条件通道数改成 `in_ch = C + 3`。后果是：

- 用 `--optical-cond` 训练的 checkpoint，在评测时被建成「无条件」结构；
- `strict=False` 的加载路径把条件投影层当作 unexpected key **静默丢弃**；
- PSNR 只掉零点几 dB，看起来像正常波动。

**修法**：新建 `diffusion/model_factory.py` 作为唯一重建入口。
`resolve_spec()` 从 checkpoint 的 `ck["args"]` 反推全部结构参数
（`in_channels` / `base` / `mult` / `attn_levels` / `native_lr` / `optical_cond` / `coord`），
`build_from_ckpt()` 用 `strict=True` 加载，失败时列出具体缺失/多余的 key。

`align` 由公式统一给出，不再各文件各写一份：

```python
@property
def align(self) -> int:
    if self.backbone != "unet":
        return 1
    stride = 2 if self.native_lr else 1
    return stride * (2 ** (len(self.mult) - 1)) * stride
```

`eval_official.py` 里 ~80 行内联构造被替换成两行，并新增
`--allow-partial-load`（带 docstring 警告：用它跑出来的数不得上报）。

**验证**：`test_p0_link.py::test_optical_cond_is_honoured_on_the_eval_side`
与 `test_mismatched_architecture_fails_loudly`。参数量守卫
（b64 → 18.5M~18.9M）确保这个入口不会随重构漂移。

### 2.2 物理损失吃的是「二次放大后的 LR」

`train_pixel.py` 原先在构造观测时用

```python
raw_lr = F.interpolate(lr_up, scale_factor=1/scale, mode="bicubic")
```

即 `bicubic(bicubic(LR))`。这样得到的不是传感器记录的低分图像，而是一张**已经过两次
插值模糊**的图。拿它做 `‖A(x̂) − LR‖` 的右端，等于让网络去匹配一个不存在的观测——
`A` 越准，损失越错。

**修法**：`forward_loss` 增加 `raw_lr` 参数，训练循环直接把真实的 `lr` 传进去；
只有调用方没传时才回退到插值（并在 docstring 里注明这是退化路径）。
纯对抗内循环同样改为 `forward_loss(lr_up_i, lr_up_i, hr, raw_lr=lr_i)`。

**验证**：`test_forward_loss_signature_accepts_raw_lr` 同时断言三个 λ 标志默认 0.0，
即**不加标志时训练与改动前逐位一致**。

### 2.3 `optics` 张量没跟着几何增广走

`data.py` 对 `coord` 做了 flip/rot90 同步变换，却把 `optics=(cosθ, sinθ)` 原样留下。
图像翻转过、方位角没翻转 → 同一张图的正负样本拿到**相反**的场方向标签。

**修法**：在增广处对 `optics` 施加同样的变换（水平翻转 `cosθ→−cosθ`，
转置时 `cosθ↔sinθ`）。这条改动只在 `--optical-cond` 生效时才有影响，
所以对历史 baseline 无副作用。

---

## 3. 光学标定：把「A_φ 能不能辨识」变成可复现的答案

### 3.1 操作子分解

```
A_φ(x; c,r,θ,δ,g) = P_g{ D₂[ K_{c,r,θ} * W_δ(x) ] }
```

| 记号 | 含义 | 实现 |
|---|---|---|
| `K_{c,r,θ}` | 各向异性高斯 PSF，`log σ` 参数化 | `GaussianPSF` |
| `W_δ` | 亚像素平移，`tanh` 约束到 ±0.5 HR px | `SubpixelWarp` |
| `D₂` | 2× 面积池化（Matlab `imresize` 的抗混叠等价物） | `decimate` |
| `P_g` | 增益 + 偏置 | `Photometric` |

三个实现细节，每一个都是踩过坑之后才定下来的：

**零填充而不是 replicate。** 对称核 + 对称填充才是自伴的，而 `vjp()` 的正确性
依赖自伴性。replicate 会让内积测试偏差到 `1.27e-3`，零填充下 `<Ax,z> = <x,Aᵀz>`
误差 `<1e-6`。

**`vjp()` 故意不含 warp 的转置。** warp 建模的是参照与观测之间的**失配**，
把残差推过逆向位移会把真实结构搬走。需要完整伴随矩阵的只有伴随性单测，
走 `vjp_full()`。

**光度偏置自动抵消。** `P(x₁) − P(x₂) = g(x₁ − x₂)`，所以只要两个参数过同一个 `P_g`，
偏置项就消失了。`photometric_residual` 因此写成 `(lr_hat − lr_obs)/g`，
而不是「先解出 bias 再减」。同一张图传两次恰为 0，这是每个 DCP 步所依赖的性质。

### 3.2 标定阶梯 D0→D3

阶梯的每一级都从**上一级被接受的结果**出发，因此更丰富的模型是严格扩展。
任一级在 val 上没有改善就立即中止——不爬一条最后一级没回报的梯子。

| 级 | 内容 | 参数量 |
|---|---|---|
| D0 | 仅 resize，操作子为恒等 | 0 |
| D1 | 单相机一个各向同性高斯 | 3 |
| D2 | PSF 宽度随场半径 (r, θ) 变化 | 5 |
| D3 | D2 + 有界 warp + 光度增益/偏置 | 11 |

**拟合对象是 `bicubic(LR)` 对观测 LR，不是网络输出。** 这一条决定了标定能否在
任何 GPU 时间之前完成：混合网络输出会让操作子「和网络一样好」，而操作子在训练前
就必须确定下来。

**拆分纪律**：`SplitGuard` 拒绝任何含 `test` 的路径，抛 `PermissionError`
（不是 `ValueError`——用 `ValueError` 表示「参数错误」的调用方会把它吞掉）。
Train 拟合、val 选择、Test 只报一次。

### 3.3 三层掩码

| 掩码 | 判据 | 用途 |
|---|---|---|
| `M_geo` | 前向/后向光流一致性 | 剔除配准不良区 |
| `M_photo` | 饱和 + 平坦（梯度下限） | 剔除过曝与无纹理区 |
| `M_detail` | 4×4 局部标准差 | 给 γ 做门控 |

监督权重 `M_sup = M_geo × M_photo`。注意 `M_detail` **不进** `M_sup`——
它是门控量，不是丢弃量。

### 3.4 损失

```
L = L_pixel + λ_phys·L_phys + λ_photo·L_photo + λ_geo·L_geo
```

三项都用 Charbonnier（鲁棒 L1 的平滑版），reduction 走**掩码均值**而不是普通均值
（普通均值会让掩码外的像素稀释梯度）。掩码先 `nearest` 缩放到损失张量的空间尺寸再扩通道——
直接广播会把掩码的角点对齐错。

`grad_ratio = ‖∇L_phys‖ / ‖∇L_pixel‖` 是这套设计的核心诊断：
它回答「物理项到底改了训练轨迹多少」。**必须在 `.backward()` 之前算**
（它消耗计算图），所以 `grad_ratio` 在计算图已被释放时抛 `RuntimeError` 并说明原因，
而不是让调用方去猜。

### 3.5 实测：为什么光学先验在这份数据上不成立

在本地 `data/RealSR(V3)` 上跑 8 对拟合 / 4 对选择：

```
canon  rung=D1  val_err=0.021086  sigma=(1.071, 1.165)
nikon  rung=D1  val_err=0.020429  sigma=(0.953, 0.983)
```

第一次跑的时候 canon 被接受了 **D2**，val 误差 `0.021168 → 0.021079`。
但检查系数发现 `a1=a2=a3=anisotropy=0`——场的部分**一个参数都没动**。
改善全部来自 `a0` 从 D1 的 σ 漂了 0.000007。这是 D1 换了个名字。

原因是 D2 用 D1 的 σ 做初值，`a0` 一上来就在对的位置，于是它可以靠微调 `a0`
拿到一点 val 改善，而真正的场项停在零。**「val 变好」不是「场依赖存在」的证据。**

所以加了 dormant 守卫：D2/D3 若 `is_effectively_global(tol=1e-3)` 为真，
就把 rung 降回上一级、清空 `field`、并记进 `rejected`。加守卫后结论翻转为：

```
VERDICT: field dependence did not pay off (stuck at D1).
         Use --calib with the D1 file; do NOT add D2/D3 on faith.
```

**D3（warp + 光度）在 canon 上是明确失败的**：`val 0.03102 vs 0.02108`，
反而变差 47%。与之独立一致的是 S1 配准诊断——全部 6 对 Train 的位移都是
恒定的 `(+0.25, +0.25)`、`quality≈0.026`，而且 bin_err **从中心到边缘递减**
（`0.0307 → 0.0263`）。也就是说这份数据的对已经对齐得很好，warp 没有东西可建模，
边缘反而比中心更平坦（原文的物理直觉是反的）。

这不是工具失败，而是工具给出的答案：**RealSR 的对齐质量足以让几何/光学残差
落到噪声以下**。因此 C2/C3/C4 这些光学臂缺少可辨识的物理量，不应据「方案说有效」
去跑。

---

## 4. 交付物清单

### 4.1 核心代码

| 文件 | 行数 | 作用 |
|---|---|---|
| `diffusion/model_factory.py` | 289 | 唯一模型重建入口，P0-1 |
| `diffusion/optics/operator.py` | 344 | `A_φ` 及其伴随 |
| `diffusion/optics/field.py` | 127 | 场坐标与低阶多项式插值 |
| `diffusion/optics/registration.py` | 197 | 配准、三层掩码 |
| `diffusion/optics/calibration.py` | 381 | D0→D3 阶梯、拆分守卫 |
| `diffusion/losses/optical.py` | 237 | 三项物理损失 + `grad_ratio` |

### 4.2 串行脚本

| 文件 | 阶段 |
|---|---|
| `scripts/server/optics/audit_ckpts.py` | S0c：全量 checkpoint 严格重建审计 |
| `scripts/server/optics/build_diagnostics.py` | S1：逐对位移、掩码、场诊断 |
| `scripts/server/optics/calibrate_optics.py` | S2：逐相机标定阶梯 |
| `scripts/server/optics/run_s0_s2.sh` | S0a→S2 串联，各级幂等 |
| `scripts/server/optics/run_s3_ablations.sh` | S3：R0 门禁 + C1/C2/C3 |
| `scripts/server/optics/launch.sh` | tmux 拉起，`mkdir` 原子锁 |

### 4.3 测试（31 项全绿）

| 文件 | 项数 | 覆盖 |
|---|---|---|
| `test_p0_link.py` | 7 | 条件变量、架构不匹配、align 公式、参数量守卫 |
| `test_optics_operator.py` | 11 | 线性性、伴随精确性、PSF 归一、极值无 NaN |
| `test_optics_calibration.py` | 13 | σ 还原、D0 胜出、**dormant 守卫**、拆分之守、图文往返 |

---

## 5. 排程与判据

### 5.1 为什么是串行 + 原子锁

`tmux has-session -t NAME` 是**前缀匹配**。用 `-t baserep` 等 `baserep2` 结束会
匹配到自己、永远等自己。脚本一律用 `-t "=name"` 精确匹配，启动锁用 `mkdir`
的原子性而不是 `pkill`——`pkill` 清理极易留下 0 个或 2 个实例，两个实例会互相
`kill-session`。

### 5.2 S3 的 R0 是硬门禁

先复跑 B64 baseline，若与底账 `34.3096` 偏离超过 0.02 dB 就**中止整条链**。
理由：光学改动带来的效应量级是 0.01~0.05 dB，漂移比效应还大时任何比较都无意义。

### 5.3 Go / No-Go

方案原文：+0.08 dB，或落在 ±0.05 dB 平手带内但 DISTS/MUSIQ 改善。
我们补一条：**平手带内必须报告 `grad_ratio`**。如果物理项梯度占比 <10% 却是平手，
说明它基本上没参与训练，「无害」不等于「有效」，不能写成成功。

C4（物理化 DCP）/ C5（HF 生成）**故意不自动化**：两者都以「A_φ 可辨识」为前提，
而 §3.5 已表明前提不成立。等 C1/C2/C3 出数再决定，避免用自动化把不该跑的实验跑成惯例。

---

## 6. 与既有结果的衔接

这套东西**没有改动任何已交付数字**，因为三个 λ 默认 0、标定文件不参与推理。
交付冠军仍是 B96 + WD-DCP + TTA = **34.5419**。

能在论文里用的两条新读数，都是负面的：

1. **「val 改善」不等于「模型变丰富」**——D2 的 val 误差确实下降了 1e-5，
   但场参数全为零。这类「伪 R²」在有大量自由参数的物理模型里是普遍陷阱，
   我们的 dormant 守卫是一个可复用的判据。
2. **数据本身否定了光学先验的必要性**——RealSR 的对齐精度使位移恒为 0.25 px、
   场残差随半径下降。这不是「我们的标定不够好」，而是「这份数据上要建模的
   物理量不存在」。

第 2 条值得单独说：方案的技术路线（显式成像链路）在**合成退化**的数据上是对的方向
（DLSS5 的场景是游戏引擎渲染，链路完全已知）。但 RealSR 是真实相机对，
链路未知且**恰好已经很准**。把前者的方法搬到后者，问题不在方法而在前提。
