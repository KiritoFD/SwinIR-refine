# RealSR / WaveSR 项目长期记忆

**唯一底账：`docs/results/RESULT_LEDGER.md`（156 份 eval.json）**；入口 `README.md`（六阶段脉络）；
算力口径 `docs/INFRA.md`；逐次 run `exp/FINAL_REPORT.md`；被取代的 27 份阶段文档在 `exp/archive/`。
本文件只记「不看文档就会踩坑」的东西。

## 硬件与远程

- RTX 4090 48G，`ds@10.222.120.101`，仓库在 **`~/realsr`**（不是 ~/RealSR），env `harness-qwen`，
  远端 `python` 不在 PATH，要用 conda 绝对路径；`~/realsr` **不是 git 仓库**，结果靠 tar 取回。
- 选 batch 按吞吐不按显存：超 ~40G 呈超线性变慢。latent-S b64 132smp/s > b112 125；
  latent-XS b96 > b320；pixel-S b28 略 > b24；pixel-XS b32 > b64。
- 加速只能上 `torch.compile`：latent-S 1.26×（值），pixel-S 1.05×（只省显存 40.8→20.7G）。

## 达成的结论（背下来）

- **交付**：stride-1 U-Net b64（18.67M）+ 预训练 + DWT λ8 + Muon 5e-3 + 移位 + WD-DCP + TTA
  = **Y 34.4632 / SSIM 0.9284**；单次前向 34.3800；Scale-96(41.19M) 34.5419（只 +0.07）。
- **杠杆排序**：stride-1/native-LR **+0.38** >> 小波+Muon+移位合计 +0.28 > 预训练 +0.09
  > base64→96 +0.07 = WD-DCP +0.07 > TTA +0.06 >> 容量 18.7M→72.5M +0.05。
- **地板**：bicubic 31.7335（旧 README 写 31.7312 是错的）；bicubic 过 VAE 往返 31.5971。
- **感知与保真对立**：最高 MUSIQ/MANIQA 是**原始单次前向**（56.02/0.3534），
  WD-DCP/TTA/大模型全都在拿感知换保真。
- **架构优势是真的**：`unet_ctrl`（骨干 + 纯基线配方，无任何外挂）34.0339 已超 SwinIR-L 33.9707。
- **容量饱和点 ~5M**，三次验证（U-Net b32/40/48、DiT、b128 72.5M、HAT-L 40.7M）。
- **上限是配准墙 34.4–35.7**，不是噪声（49 dB）。
- flow 全线否（pixel 26.79 / latent 28.36 / HF-flow 31.07 且 scale 增大单调崩）；Mamba 否（33.42）。

### 感知指标的真实参照点（2026-10 实测，背下来）

官方 Test 100 对，**用与模型输出相同的打分器测 GT 本身**：

| 指标 | GT | 我们(R0) | 含义 |
|---|---:|---:|---|
| MUSIQ ↑ | **58.2431** | 56.1972 | 真实差距 +2.05（是参照点，**不是数学上界**） |
| MANIQA ↑ | **0.3273** | **0.3547** | **我们已经比 GT 高 0.027** |
| NIQE ↓ | **5.0911** | 6.8112 | 差距 −1.72 |

- **MANIQA 已越过 GT → 不能当优化目标**，只能当不退化守卫。它偏爱更平滑/
  更干净的图，把 GT 的噪点当缺陷。任何「MANIQA 再涨」的说法都要先解释这一点。
- **MUSIQ 目标 ≈57.2（+1.0）**，不要写「追平 GT」；同时**必须加人工盲评**
  （MUSIQ 也能被过锐化推高）。引用任何 NR 指标前先报 GT 那一行。

### RealSR 有真实局部几何残差（E0 已测，2026-10）

**数据集归属别搞错**：RealSR（Cai ICCV2019）= **单台 DSLR 改焦距**；
分光镜双机 = ImagePairs（Joze CVPRW2020）。变焦移动有效光心、改变畸变，
**配准后留残差是应该发生的**。

`diag_geometry_e0.py` 实测（4×4 分块，40 对）：偏离全局位移 **0.23–0.28 px**
= 估计器噪声的 **13–16 倍**，与纹理相关 r=−0.06~−0.23（**非纹理偏差**）。
加密到 8×8：偏差涨到 **0.47 px（27×）**，而**径向斜率 t 从 +2.29 掉到 −0.56 且变号**
→ **残差是斑块状配准残差，不是平滑径向畸变**。
→ **5 参数径向模型抓不住它**（这也是 D2/D3 识别不出来的原因）；
→ 要用局部/稠密模型，不要加畸变参数。
⚠️ E0 只证明「存在、非纹理、非平滑」，**没证明稠密匹配能抓到**（IDW 只改善 10–14%）。

### 训练种子噪声（E1a 实测，3 seeds，**判任何臂之前先看这个**）

R0 同配方三个种子（42 / 2024 / 3407）的官方 Test 100 对读数：

| 指标 | 范围 | spread | **sd** |
|---|---|---:|---:|
| PSNR-Y | 34.4139–34.4399 | 0.0260 | **0.0133** |
| DISTS | 0.1152–0.1165 | 0.0013 | **0.0007** |
| MANIQA | 0.3533–0.3547 | 0.0014 | **0.0007** |
| NIQE | 6.774–6.811 | 0.0370 | **0.0199** |
| MUSIQ | 56.197–56.330 | 0.1330 | **0.0685** |

**效应 < 1 sd = 噪声；1–2 sd 弱；>2 sd 才值得追，且单种子仍不算成立。**

⚠️ **最重要的方法学教训**：**用 100 对测试图做配对 bootstrap 判显著性是在回答
错误的问题。** 它衡量「差异在测试图上是否一致」，不衡量「重训后是否重现」。
n=100 时 0.005 dB 也有很窄的 CI，但**训练本身的种子 sd 是 0.0133 dB**。
**复制的单位是训练 run，不是测试图像。** S3 六个臂全部只跑 1 个种子，
所以那批 `[+0.004,+0.061]` 之类的「显著」都只描述测试集。

### S3 消融的真实状态（按种子 sd 重判）

| 臂 | ΔPSNR | /sd | 状态 |
|---|---:|---:|---|
| C1 掩码加权 | −0.0093 | 0.7 | **跨种子不通过（已撤回）** |
| C2_canon | +0.0279 | 2.1 | 单种子，值得再测 |
| C2_nikon | +0.0327 | 2.5 | 单种子，最大正效应，但以感知为代价 |
| C3_λ0.02 | −0.0476 | 3.6 | 单种子，最大负效应 |
| C3_λ0.10 | +0.0005 | 0.0 | 零 |

**C1 撤回的具体原因**：三个种子下 PSNR/MANIQA/NIQE 符号全翻转；
MANIQA 均值 **−0.0015**（变差）；**MUSIQ 均值 −0.310 = 4.5 sd（显著变差）**。
初版说的「DISTS/MANIQA/NIQE 三项显著改善」只在 seed 42 成立。
只有 DISTS 三seed 符号一致，但均值 1.3 sd < 种子散布。

### 两个统计/测量陷阱（踩过）

- **`|mean|/sd_场景间` 是标准化效应量，不是均值检验**。正确用 `t = mean/(sd/√n)`。
  曾把 0.37 当 p 值读，得出「无视差」的错误结论；实际 Canon t=+2.29、Nikon t=+2.27。
- **`estimate_shift` 默认 `iters=5` 的分辨率是 0.25 px**（步长 4→2→1→0.5→0.25），
  真值 0.2 px 会被估成 0.25。**要测亚像素效应必须 `iters=8`（RMSE 0.018 px）**。


## 指标口径（错一次就白算）

- 官方：limited-range Y（BT.601 16-235）、uint8、crop=0、shave=0、tile 64/pad 16、100 对均值。
- **参数量只用 `sum(p.numel() for p in net.parameters())`**。数 state_dict 会把
  `relative_position_index` 等 int64 buffer 算进去（SwinIR 14.41M→真值 11.75M，SRFormer 16.37M→10.40M）。
- **MFU 只认 fwd+bwd 口径**；forward-only 系统低估 ~3×。U-Net b64 20.0%、b128 34.7%、DiT-S 30.8%。
- baseline 阶梯各臂共享的是样本**上限** 1.28M，不是同等消耗（HAT-L 0.20M / SwinIR 1.06M），引用必须带注。

## 排障（真踩过）

- **`pkill -f "<脚本名>"` 会自杀**（ssh 的 `bash -c` 命令行含该串）→ 用 `[c]hain_afte` 自排除。
- **`tmux has-session -t NAME` 是前缀匹配**：`baserep` 匹配到 `baserep2` 自己 → 死锁。精确写 `-t '=baserep'`。
- `start_36h.sh` 遇同名 session 打印提示并 `exit 0`；被 kill 的链路会留**死 session** 让后续阶段静默跳过。
- 后台链路用 mkdir 原子锁启动器；单靠 pkill 会留 0 或 2 个实例（两个实例互相 kill-session）。
- **改网络结构必须同步 eval 端构造**：scale96 有 2/4 段评估崩在 `Unexpected key(s): opt_embed.mlp.*`。
- `model.align = in_stride × 2^(levels-1) × out_scale`（=32）；尺寸非 align 倍数要先 pad 再裁回（1000%32=8）。
- `eval_official.py` 经 `| tee` 块缓冲，**别用 tail 判进度**，看进程 + nvidia-smi。
- 评估成本：pixel flow 9–10 s/NFE/对（100 对 @NFE16 ≈ 4 h）；latent flow ~7 min；reg ~12 min。
- Windows 写 `.sh` 必须 LF（`write_text` 会写 CRLF → 远端 syntax error）。git 已加 `.gitattributes` 强制。
- 本机跑 torch 用 `C:\Users\xy\AppData\Local\Programs\Python\Python312\python.exe`（只够 smoke）。
  `python` 里 `glob(os.path.join(ROOT,'a/**/b'))` 不递归，要用 `os.path.join(ROOT,'a','**','b')`。
- 国内：`HF_ENDPOINT=https://hf-mirror.com`（huggingface.co 不通）。

## 课程汇报 PPT（`docs/slides_new/`，13 页，slidep 驱动）

页序 `["01","02","03","11","05","06","07","12","14","13","08","09","10"]`，**页序 ≠ 文件编号**：
`11`=上限（第 4 页）、`12`=存算比（第 8 页）、`14`=infra MFU 大表（第 9 页）、`13`=Mamba 失败（第 10 页）、
`08/09/10`=结论三页（11–13 页）。`04.slide`、`03_tmp.slide` 已删。
流程：`Write slides/NN.slide` → `slidep lint` 必须 `ok:true` → `slidep upsert-dsl --page-index N-1`；
定稿才跑全量 `rebuild.py`（30–130s，带 3 次重试 + `"failures":[]` 校验）。
单页改动不要全量重建，用 upsert + PowerPoint COM 导 PNG 核对（`slidep screenshot` 本机不可用）。

**坑①：横向分栏写死宽度，列宽总和 ≤ 1140px**（1280−70−70）。超了会溢出，且诊断被塞进同一 message
尾部截断成 "and N more"。排查：逐行删后重跑 lint。中文按 1、西文按 0.55 估宽。
**坑②：`<Table>` 不支持 `columnWidths`**（不报错但无效），列宽按内容分配且宽内容列权重高 →
长文案列把数值列挤到折行。唯一手段是**压缩最宽列文案**：4 个指标别塞一格（拆 4 列、用短表头、
靠金色字+深色底分组）、名称列只留名称+参数、表头能省则省、边距 70→56。
**坑③：lint 报 `bottom+Npx` 指向 Table 时，改 Table 的 height 无效**（按行数撑最小高度），必须上移外层 top。
**坑④：右栏卡片组溢出优先压内层 padding/gap/lineHeight**（比移外层 top 省事）。
**坑⑤：副标题折成 2 行就报 bottom 溢出** → 压到一行（≤75 字符）或把进度信息挪进标题括号。

其他硬约束：`Math` 必须 `latex=` + `width` + `display` 且**不能有子元素**（留 20–40px 余量）；
inline `<svg>` 必须显式 width/height；`<Image>` 的 src 相对 PPTX 目录解析**必须绝对路径**；
**emoji 渲染成方框**；写文件必须 `newline='\n'`。
改页码的批量替换**必须用 `</Text>` 做锚点**（否则误改数据里的 `xx.09 / 10.xx`）。

**用户语言规范**：零内部黑话、零比喻词（墙/地板/天花板/抹平）、零营销句式（先说清/换句话说）、
不贴命令行、不要目录页与章节扉页、技术路线按综述口径（CNN→Transformer→GAN→扩散，各自优劣）、
数据优先于叙述、**全篇字号 ≥ 12px**、负面结果可用幽默语气（如「Mamba Out!」）。
