# -*- coding: utf-8 -*-
"""Generate upgraded schematic diagrams for PPT & report:
1) scratch/math_pngs/pair_diagram.png (RealSR V3 shooting + preprocessing + real vs synthetic contrast)
2) G:/RealSR/docs/figs/fig_wavelet_loss_arch.png (Conditional Mean Blur vs Parseval Haar DWT + 4-Shift Mechanism)
3) G:/RealSR/docs/figs/fig_roofline_unet_shape.png (RTX 4090 Roofline log-log + 1:1:2:8 vs 1:2:4:4 scaling proof)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGS = Path(r"G:\RealSR\docs\figs")
MATH_DIR = Path(r"C:\Users\xy\.t3\userdata\providers\antigravity\ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32\antigravity-acp\brain\969b315b-cb7c-438b-950c-3d0dccb9ade6\scratch\math_pngs")
MATH_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 280,
    "savefig.dpi": 280,
})

DEEP = "#0E3F8C"
MID = "#1E4FA8"
TEAL = "#0F766E"
RED = "#C53030"
AMBER = "#D97706"
SLATE = "#475569"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=DEEP, lw=1.2, ls="-", rad=0.6, zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, col=SLATE, lw=1.35, ls="-", zorder=5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.52",
                                color=col, lw=lw, linestyle=ls), zorder=zorder)


def make_pair_diagram():
    out = MATH_DIR / "pair_diagram.png"
    fig, ax = plt.subplots(figsize=(7.2, 3.35), dpi=280)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 50)
    ax.axis("off")

    # Left acquisition chain
    rbox(ax, 1.5, 4.0, 66.5, 43.0, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, ls="--", zorder=1)
    ax.text(3.2, 44.3, "RealSR V3 双焦距实拍与数据预处理流水线 (×2 任务)", fontsize=9.2, fontweight="bold", color=DEEP)

    rbox(ax, 3.0, 15.0, 11.5, 22.0, fc="#EFF6FF", ec=DEEP, lw=1.3)
    ax.text(8.75, 28.0, "同一静态\n物理场景", ha="center", va="center", fontsize=9.2, fontweight="bold", color=DEEP)
    ax.text(8.75, 19.2, "Canon 5D3\nNikon D810", ha="center", va="center", fontsize=7.5, color=SLATE)

    rbox(ax, 18.0, 29.0, 19.5, 11.5, fc="#FFFFFF", ec=MID, lw=1.2)
    ax.text(27.75, 36.8, "短焦距广角实拍", ha="center", fontsize=8.8, fontweight="bold", color=MID)
    ax.text(27.75, 32.0, "LR [H, W, 3] (uint8)", ha="center", fontsize=7.6, color=SLATE)
    arr(ax, 14.9, 32.5, 17.6, 34.5, col=DEEP)

    rbox(ax, 18.0, 11.0, 19.5, 11.5, fc="#FFFFFF", ec=TEAL, lw=1.2)
    ax.text(27.75, 18.8, "长焦距光学变焦", ha="center", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(27.75, 14.0, "HR [2H, 2W, 3]", ha="center", fontsize=7.6, color=SLATE)
    arr(ax, 14.9, 19.5, 17.6, 16.5, col=TEAL)

    # Registration & Crop
    rbox(ax, 41.0, 29.0, 24.5, 11.5, fc="#E2E8F0", ec=SLATE, lw=1.2)
    ax.text(53.25, 36.8, "LR 训练切片与缓存", ha="center", fontsize=8.6, fontweight="bold", color="#1E293B")
    ax.text(53.25, 32.0, "64×64×3 · 随机翻转/旋转", ha="center", fontsize=7.4, color=SLATE)
    arr(ax, 37.9, 34.7, 40.6, 34.7, col=DEEP)

    rbox(ax, 41.0, 11.0, 24.5, 11.5, fc="#ECFDF5", ec=TEAL, lw=1.2)
    ax.text(53.25, 18.8, "HR 整除对齐 (modcrop4)", ha="center", fontsize=8.6, fontweight="bold", color=TEAL)
    ax.text(53.25, 14.0, "128×128×3 · 406 训 / 100 测", ha="center", fontsize=7.4, color=SLATE)
    arr(ax, 37.9, 16.7, 40.6, 16.7, col=TEAL)

    # Vertical dashed arrow for residual
    ax.plot([53.25, 53.25], [22.9, 28.6], color=RED, ls="--", lw=1.4, zorder=4)
    ax.text(53.25, 25.8, "官方迭代像素配准后仍余\n0.2–0.5 px 斑块错位残差",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.8), zorder=6)

    # Bottom mini bar of split
    rbox(ax, 3.0, 5.2, 62.5, 4.0, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, rad=0.35)
    ax.text(34.25, 7.2, "×2 划分：406 训 (390+16 val) + 100 测 | 迭代像素配准 (Cai et al. §3.3)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=DEEP)

    # Right contrast panel
    rbox(ax, 70.5, 4.0, 36.0, 43.0, fc="#FFFBEB", ec="#F59E0B", lw=1.3, rad=0.8)
    ax.text(88.5, 43.4, "真实超分 vs 合成超分", ha="center", fontsize=10.0, fontweight="bold", color="#92400E")

    rbox(ax, 72.5, 27.5, 32.0, 12.2, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, rad=0.5)
    ax.text(88.5, 36.8, "传统合成数据集 (DIV2K Bicubic)", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax.text(88.5, 31.8, "• 由 HR 经已知固定核解析下采样\n• 空间严格像素对齐，无位置变化模糊", ha="center", fontsize=7.4, color="#334155", linespacing=1.3)

    rbox(ax, 72.5, 11.5, 32.0, 14.0, fc="#FEF2F2", ec="#F87171", lw=1.1, rad=0.5)
    ax.text(88.5, 22.8, "RealSR V3 真实物理采集", ha="center", fontsize=8.3, fontweight="bold", color=RED)
    ax.text(88.5, 16.5, "• 变焦位移改变光心与透镜畸变\n• 模糊核逐图、逐区域非平稳变化\n• HR 真值含轻微相机散粒噪声", ha="center", fontsize=7.4, color="#1E293B", linespacing=1.28)

    ax.text(88.5, 7.0, "=> 亚像素错位显著压低实测 PSNR", ha="center", fontsize=7.8, fontweight="bold", color=RED)

    fig.tight_layout()
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved pair_diagram to", out)


def make_wavelet_loss_arch():
    out = FIGS / "fig_wavelet_loss_arch.png"
    fig, ax = plt.subplots(figsize=(12.2, 2.75), dpi=260)
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 27.5)
    ax.axis("off")

    # Left: Conditional mean illustration
    rbox(ax, 1.0, 1.5, 36.5, 24.5, fc="#FFF5F5", ec="#FCA5A5", lw=1.1)
    ax.text(19.25, 23.6, "(a) 为什么纯粹 L1/L2 损失会把纹理抹平？", ha="center", fontsize=9.2, fontweight="bold", color=RED)
    rbox(ax, 2.8, 13.5, 10.2, 7.8, fc="#FFFFFF", ec=SLATE, lw=1.0)
    ax.text(7.9, 17.4, "同一个 LR\n纹理缺失高\n频相位不确定", ha="center", va="center", fontsize=7.4, color="#1E293B")
    rbox(ax, 16.0, 17.5, 10.0, 4.2, fc="#DBEAFE", ec=DEEP, lw=1.0)
    ax.text(21.0, 19.6, "真值解 x₁ (相位+)", ha="center", va="center", fontsize=7.2, color=DEEP, fontweight="bold")
    rbox(ax, 16.0, 11.8, 10.0, 4.2, fc="#DBEAFE", ec=DEEP, lw=1.0)
    ax.text(21.0, 13.9, "真值解 x₂ (相位-)", ha="center", va="center", fontsize=7.2, color=DEEP, fontweight="bold")
    arr(ax, 13.2, 18.8, 15.7, 19.6, col=SLATE, lw=1.0)
    arr(ax, 13.2, 16.0, 15.7, 13.9, col=SLATE, lw=1.0)
    rbox(ax, 28.0, 13.5, 8.2, 7.8, fc="#FEE2E2", ec=RED, lw=1.2)
    ax.text(32.1, 17.4, "MSE → 条件均值\nL1 → 条件中位数\n正负相位抵消变平", ha="center", va="center", fontsize=7.1, fontweight="bold", color=RED)
    arr(ax, 26.2, 19.4, 27.8, 18.0, col=RED, lw=1.0)
    arr(ax, 26.2, 14.0, 27.8, 16.2, col=RED, lw=1.0)
    ax.text(19.25, 5.2, "单纯把 U-Net 扩容 3.9× (18.7M→72.5M) 仅 +0.05 dB：\n瓶颈不在模型表达力，而在目标函数趋向条件均值",
            ha="center", va="center", fontsize=7.6, color="#7F1D1D", fontweight="bold")

    # Middle: Parseval Haar DWT + 4-Shift
    rbox(ax, 39.2, 1.5, 45.0, 24.5, fc="#F0FDF4", ec="#5EEAD4", lw=1.2)
    ax.text(61.7, 23.6, "(b) 本文破局：正交 Haar DWT (λ=8) + 4 向平移集成", ha="center", fontsize=9.2, fontweight="bold", color=TEAL)

    rbox(ax, 40.8, 12.2, 9.6, 8.6, fc="#FFFFFF", ec=DEEP, lw=1.1)
    ax.text(45.6, 16.5, "输出 ŷ 与真值 y\n同时做 4 种循环平移\nδ∈{(0,0),(1,0),\n(0,1),(1,1)}", ha="center", va="center", fontsize=7.1, color="#1E293B")

    arr(ax, 50.6, 16.5, 52.8, 16.5, col=TEAL, lw=1.2)

    rbox(ax, 53.0, 11.2, 13.5, 10.6, fc="#FFFFFF", ec=TEAL, lw=1.2)
    ax.text(59.75, 19.5, "2级正交 Haar DWT", ha="center", fontsize=7.8, fontweight="bold", color=TEAL)
    rbox(ax, 54.0, 15.4, 5.4, 3.0, fc="#E2E8F0", ec=SLATE, lw=0.8, rad=0.2)
    ax.text(56.7, 16.9, "LL 剔除", ha="center", va="center", fontsize=6.8, color=SLATE, fontweight="bold")
    rbox(ax, 60.0, 15.4, 5.5, 3.0, fc="#CCFBF1", ec=TEAL, lw=0.9, rad=0.2)
    ax.text(62.75, 16.9, "HL 垂直", ha="center", va="center", fontsize=6.8, color=TEAL, fontweight="bold")
    rbox(ax, 54.0, 11.8, 5.4, 3.0, fc="#CCFBF1", ec=TEAL, lw=0.9, rad=0.2)
    ax.text(56.7, 13.3, "LH 水平", ha="center", va="center", fontsize=6.8, color=TEAL, fontweight="bold")
    rbox(ax, 60.0, 11.8, 5.5, 3.0, fc="#99F6E4", ec=TEAL, lw=1.0, rad=0.2)
    ax.text(62.75, 13.3, "HH 对角", ha="center", va="center", fontsize=6.8, color="#064E3B", fontweight="bold")

    arr(ax, 66.7, 16.5, 68.9, 16.5, col=TEAL, lw=1.2)
    rbox(ax, 69.1, 12.2, 13.6, 8.6, fc="#FFFFFF", ec=DEEP, lw=1.1)
    ax.text(75.9, 16.5, "仅显式约束高频 L1\nParseval 正交能量分解\n低频精度由实验验证\n(单次前向 MUSIQ 56.02)", ha="center", va="center", fontsize=7.0, color=DEEP, fontweight="bold")

    ax.text(61.7, 5.2, "关键对照：局部紧支撑 Haar 显著击败全局频域头及冗余小波基；\n4 向二进循环平移以极低代价消除离散下采样对 1 px 位移的敏感跳变",
            ha="center", va="center", fontsize=7.5, color="#064E3B", fontweight="bold")

    # Right: Single-stream vs Failed Dual-Branch
    rbox(ax, 85.8, 1.5, 35.2, 24.5, fc="#EFF6FF", ec=MID, lw=1.2)
    ax.text(103.4, 23.6, "(c) 结构抉择：损失解耦 vs 网络拆路", ha="center", fontsize=9.2, fontweight="bold", color=DEEP)

    rbox(ax, 87.6, 13.2, 31.6, 7.8, fc="#FFFFFF", ec=TEAL, lw=1.2)
    ax.text(103.4, 18.6, "√ 本文采用：统一单路骨干 + 损失端解耦", ha="center", fontsize=7.8, fontweight="bold", color=TEAL)
    ax.text(103.4, 15.2, "保留深层高低频跨通道特征融合 → PSNR-Y 34.31 dB", ha="center", fontsize=7.3, color="#1E293B")

    rbox(ax, 87.6, 3.6, 31.6, 7.8, fc="#FEF2F2", ec=RED, lw=1.1)
    ax.text(103.4, 9.0, "× 证伪方案：双路小波拆频网络", ha="center", fontsize=7.8, fontweight="bold", color=RED)
    ax.text(103.4, 5.6, "强行拆开高低频分支切断语义交互 → 仅 33.85 dB (−0.46)", ha="center", fontsize=7.3, color="#7F1D1D")

    fig.tight_layout()
    fig.savefig(out, transparent=False, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved wavelet_loss_arch to", out)


def make_wddcp_infer_diagram():
    """Dedicated crisp 3-step schematic for PPT P07 Left: WD-DCP inference zero-touch HF consistency."""
    out = FIGS / "fig_wddcp_infer.png"
    fig, ax = plt.subplots(figsize=(6.0, 4.4), dpi=260)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 44)
    ax.axis("off")

    rbox(ax, 1.0, 1.0, 58.0, 42.0, fc="#F0FDFA", ec="#5EEAD4", lw=1.2, rad=0.8, zorder=1)
    ax.text(30.0, 40.3, "免训练小波一致性投影 (WD-DCP)：推理只纠低频，零改高频",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=TEAL)

    rbox(ax, 3.5, 30.2, 53.0, 7.2, fc="#EFF6FF", ec=DEEP, lw=1.2, rad=0.5)
    ax.text(30.0, 35.1, r"网络回归输出 $\hat{x}$（经 Haar 高频损失 + 4 向平移训练 · 单前向 MUSIQ 56.02）",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=DEEP)
    ax.text(30.0, 32.1, "① 退化投影计算观测残差：Δ = η · Up( Down($\\hat{x}$ * G_σ) − y_LR ) ,   η = 0.12",
            ha="center", va="center", fontsize=7.8, color="#1E293B")

    arr(ax, 30.0, 29.8, 30.0, 26.8, col=TEAL, lw=1.5)

    rbox(ax, 3.5, 16.5, 53.0, 9.8, fc="#FFFFFF", ec=TEAL, lw=1.3, rad=0.5)
    ax.text(30.0, 24.4, "② 1 级正交 Haar 小波解耦残差：DWT(Δ) → [ Δ_LL ,  α_HF · Δ_HF ]",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEAL)
    rbox(ax, 6.2, 18.0, 22.0, 4.4, fc="#CCFBF1", ec=TEAL, lw=1.0, rad=0.3)
    ax.text(17.2, 20.2, "低频支路 Δ_LL：保留\n对齐全局亮度与低频色彩", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#064E3B")
    rbox(ax, 31.8, 18.0, 22.0, 4.4, fc="#FEE2E2", ec=RED, lw=1.0, rad=0.3)
    ax.text(42.8, 20.2, "高频支路 Δ_HF：严格置零\nα_HF = 0，保护纹理零损伤", ha="center", va="center", fontsize=7.4, fontweight="bold", color=RED)

    arr(ax, 30.0, 16.1, 30.0, 13.1, col=TEAL, lw=1.5)

    rbox(ax, 3.5, 2.5, 53.0, 10.1, fc=DEEP, ec=DEEP, lw=1.4, rad=0.6)
    ax.text(30.0, 10.3, "③ 低频回代修正 + 8 重几何自集成 (D4-TTA)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FDE047")
    ax.text(30.0, 7.2, "x_out = $\\hat{x}$ − IDWT([Δ_LL, 0])   →   高频增量严格为 0.000000",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF")
    ax.text(30.0, 4.3, "WaveSR 18.7M：PSNR-Y 34.46 dB (+0.15) · SSIM 0.9284 · DISTS 0.1162→0.1138",
            ha="center", va="center", fontsize=7.6, color="#DBEAFE", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, transparent=False, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved wddcp infer diagram to", out)


def make_roofline_unet_shape():
    out = FIGS / "fig_roofline_unet_shape.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 2.95), dpi=260, gridspec_kw={"width_ratios": [1.15, 1.0]})

    ai = np.logspace(0, 4.4, 300)
    roof = np.minimum(1.008 * ai, np.full_like(ai, 165.2))
    ax1.loglog(ai, roof, color=DEEP, lw=2.3, label="RTX 4090 天花板 (165.2 TF / 1008 GB/s)")
    ax1.axvline(164.0, color=RED, ls="--", lw=1.3, label="Roofline 拐点 I★ = 164 FLOP/byte")

    pts = [
        (1962, 50.8, "DiT-S (1962 · 50.8 TFLOPS)\n64% 耗在 4096-token 注意力 (仅 31.7 图/秒)", RED, (1962, 215), "center"),
        (12422, 57.4, "U-Net 宽128 (57.4 TF · 34.7% MFU)", MID, (12400, 102), "right"),
        (12422, 33.1, "U-Net WaveSR 宽64 (20.0% MFU)\n同口径 233 图/秒 (快 DiT 7.4×)", TEAL, (7800, 20), "right"),
        (12422, 15.3, "U-Net 宽32 (9.3% MFU · 窄通道降效)", SLATE, (7800, 6.0), "right"),
    ]
    for x, y, lb, col, xy_t, ha_v in pts:
        ax1.scatter([x], [y], s=72, color=col, zorder=6, edgecolors="white", linewidth=1.0)
        ax1.annotate(lb, xy=(x, y), xytext=xy_t, textcoords="data", ha=ha_v, va="center",
                     fontsize=6.9, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95))

    ax1.set_xlim(2, 30000)
    ax1.set_ylim(2, 340)
    ax1.set_xlabel("算术强度 Arithmetic Intensity (FLOP / byte)", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("实测算力 (TFLOPS, 训练口径)", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax1.set_title("RTX 4090 Roofline 诊断：均远在拐点右侧，算力形态决定速度", fontsize=9.4, fontweight="bold", color=DEEP)
    ax1.grid(True, which="both", ls=":", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=6.9, framealpha=0.94)

    levels = ["L1 (128²)", "L2 (64²)", "L3 (32²)", "L4 (16²)"]
    x_idx = np.arange(4)
    p_old = 100.0 * (np.array([1, 1, 2, 8], dtype=float) ** 2) / 70.0
    p_new = 100.0 * (np.array([1, 2, 4, 4], dtype=float) ** 2) / 37.0
    w = 0.35
    b1 = ax2.bar(x_idx - w / 2, p_old, width=w, color="#94A3B8", label="原 1:1:2:8 (36.9M · 91.4% 参数挤在 L4)")
    b2 = ax2.bar(x_idx + w / 2, p_new, width=w, color=TEAL, label="最优 1:2:4:4 (18.7M · 前三级 c·s=8192)")
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=7.1, color=SLATE)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=7.1, fontweight="bold", color=TEAL)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(levels, fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("各级参数占总参数比例 (%)", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.set_title("解析推导 $c_l \\cdot s_l = 8192$：1:2:4:4 消除最小层参数堆砌 (参数减半)", fontsize=9.4, fontweight="bold", color=DEEP)
    ax2.grid(True, axis="y", ls=":", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out, transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved roofline_unet_shape to", out)


def make_standalone_roofline_and_shape():
    """Dedicated crisp figures for PPT P04 (1:2:4:4) and P05 (Roofline, ZERO dot/text collisions!)."""
    fig1, ax1 = plt.subplots(figsize=(6.4, 4.4), dpi=260)
    ai = np.logspace(0, 4.4, 300)
    roof = np.minimum(1.008 * ai, np.full_like(ai, 165.2))
    ax1.loglog(ai, roof, color=DEEP, lw=2.5, label="RTX 4090 天花板 (165.2 TF / 1008 GB/s)")
    ax1.axvline(164.0, color=RED, ls="--", lw=1.5, label="Roofline 拐点 I★ = 164 FLOP/byte")
    pts = [
        (1962, 50.8, "DiT-S (1962 · 50.8 TFLOPS · 30.8% MFU)\n64% 耗在 4096-token 注意力 (仅 31.7 img/s)", RED, (1962, 215), "center"),
        (12422, 57.4, "U-Net 宽128 (57.4 TF · 34.7% MFU)", MID, (12400, 102), "right"),
        (12422, 33.1, "U-Net WaveSR 宽64 (33.1 TF · 20.0% MFU)\n同口径 233 图/秒 (快 DiT 7.4×)", TEAL, (7800, 20), "right"),
        (12422, 15.3, "U-Net 宽32 (15.3 TF · 9.3% MFU · 窄通道降效)", SLATE, (7800, 5.8), "right"),
    ]
    for x, y, lb, col, xy_t, ha_v in pts:
        ax1.scatter([x], [y], s=84, color=col, zorder=6, edgecolors="white", linewidth=1.2)
        ax1.annotate(lb, xy=(x, y), xytext=xy_t, textcoords="data", ha=ha_v, va="center",
                     fontsize=8.0, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15))
    ax1.set_xlim(2, 32000)
    ax1.set_ylim(2, 350)
    ax1.set_xlabel("模型算术强度 Arithmetic Intensity (FLOP / byte)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("实测算力 TFLOPS (fwd+bwd 统一口径)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_title("RTX 4090 Roofline：全员计算受限，算力形态决定速度", fontsize=10.6, fontweight="bold", color=DEEP)
    ax1.grid(True, which="both", ls=":", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.95)
    fig1.tight_layout()
    fig1.savefig(FIGS / "fig_roofline.png", transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(5.9, 3.85), dpi=260)
    levels = ["L1 (128²)", "L2 (64²)", "L3 (32²)", "L4 (16²)"]
    x_idx = np.arange(4)
    p_old = 100.0 * (np.array([1, 1, 2, 8], dtype=float) ** 2) / 70.0
    p_new = 100.0 * (np.array([1, 2, 4, 4], dtype=float) ** 2) / 37.0
    w = 0.35
    b1 = ax2.bar(x_idx - w / 2, p_old, width=w, color="#94A3B8", label="原 1:1:2:8 (36.9M · 91.4% 参数挤在 L4)")
    b2 = ax2.bar(x_idx + w / 2, p_new, width=w, color=TEAL, label="最优 1:2:4:4 (18.7M · 前三级 c·s=8192)")
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", fontsize=8.4, color=SLATE)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", fontsize=8.6, fontweight="bold", color=TEAL)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(levels, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("各级参数占总参数比例 (%)", fontsize=9.6, fontweight="bold", color="#1E293B")
    ax2.set_title("解析推导 $c_l \\cdot s_l = 8192$ → 1:2:4:4 (算力各稳 30.8%)", fontsize=10.5, fontweight="bold", color=DEEP)
    ax2.grid(True, axis="y", ls=":", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.94)
    fig2.tight_layout()
    fig2.savefig(FIGS / "fig_unet_shape.png", transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig2)
    print("Saved standalone fig_roofline.png and fig_unet_shape.png")


if __name__ == "__main__":
    make_pair_diagram()
    make_wavelet_loss_arch()
    make_wddcp_infer_diagram()
    make_roofline_unet_shape()
    make_standalone_roofline_and_shape()
