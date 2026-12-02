# -*- coding: utf-8 -*-
"""Generate clean, academic-terminology figures in G:/RealSR/docs/figs/ (no internal repo codenames)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

OUT = Path(r"G:\RealSR\docs\figs")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 11.0,
    "axes.titlesize": 12.0,
    "axes.labelsize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 240,
    "savefig.dpi": 240,
})

DEEP_BLUE = "#0E3F8C"
MID_BLUE = "#1E4FA8"
LIGHT_BLUE = "#5B8DEF"
SLATE = "#64748B"
RED = "#D9534F"
AMBER = "#D97706"
GOLD = "#F59E0B"
TEAL = "#0F766E"


def make_fig1_backbone():
    """Focused clean Stride-1 Residual U-Net backbone diagram (zero internal codenames)."""
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EFF6FF", ec=DEEP_BLUE, tc=DEEP_BLUE, lw=1.5, fs=10.5, subfs=8.8, subcol="#334155"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=subfs, color=subcol)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, color="#334155", lw=1.4, ls="-", label="", lpos=(0, 0)):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.40,head_length=0.60",
                                    color=color, lw=lw, linestyle=ls))
        if label:
            ax.text(lpos[0], lpos[1], label, ha="center", va="center", fontsize=9.2, color=color, fontweight="bold")

    z = FancyBboxPatch((1.5, 11.5), 105.0, 48.0, boxstyle="round,pad=0.4,rounding_size=1.4",
                       facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--")
    ax.add_patch(z)
    ax.text(54.0, 57.0, "Stride-1 残差 U-Net 主干（WaveSR 18.7M · 通道倍率 1:2:4:4 · 目标分辨率入口）",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color=DEEP_BLUE)

    box(3.0, 39.5, 10.5, 10.8, "LR 输入", "[B,3,H,W]\n64×64", fc="#E2E8F0", ec="#475569", tc="#1E293B")
    arrow(13.9, 44.9, 20.6, 44.9, label="Bicubic ×2", lpos=(17.25, 51.8))
    box(21.0, 39.5, 12.2, 10.8, "高分网格", "[B,3,2H,2W]\n3×3 Stem(s=1)", fc="#DBEAFE", ec=MID_BLUE, tc=DEEP_BLUE, fs=10.5, subfs=8.5)

    box(36.0, 40.5, 12.6, 9.5, "L1 编码", "128² · 64ch\nc·s = 8192", fc="#DBEAFE", ec=DEEP_BLUE, fs=10.2, subfs=8.5)
    arrow(33.6, 44.9, 35.7, 44.9)

    box(40.5, 27.5, 13.0, 9.0, "L2 编码", "64² · 128ch\nc·s = 8192", fc="#BFDBFE", ec=DEEP_BLUE, fs=10.2, subfs=8.5)
    arrow(41.5, 40.2, 43.8, 36.8, label="↓2", lpos=(40.0, 38.5))

    box(45.5, 14.5, 13.5, 8.8, "L3 + 注意力", "32² · 256ch\nc·s = 8192", fc="#93C5FD", ec=DEEP_BLUE, fs=10.2, subfs=8.5)
    arrow(47.2, 27.2, 49.4, 23.6, label="↓2", lpos=(45.6, 25.4))

    box(61.5, 12.8, 14.2, 8.2, "L4 瓶颈+注意力", "16² · 256ch", fc=DEEP_BLUE, ec=DEEP_BLUE, tc="#FFFFFF", fs=9.8, subfs=8.8, subcol="#FEF08A")
    arrow(59.3, 17.5, 61.2, 17.5)

    box(78.2, 14.5, 13.5, 8.8, "L3' + 注意力", "32² · 256ch", fc="#A7F3D0", ec=TEAL, tc="#064E3B", fs=10.2, subfs=8.5)
    arrow(76.0, 17.5, 77.9, 17.5)

    box(83.2, 27.5, 13.2, 9.0, "L2' 解码", "64² · 128ch", fc="#A7F3D0", ec=TEAL, tc="#064E3B", fs=10.2, subfs=8.5)
    arrow(86.8, 23.6, 88.8, 27.2, label="↑2", lpos=(90.8, 25.4))

    box(89.5, 40.5, 14.8, 9.5, "L1' 零初始化头", "128² · 64ch\n输出残差 Δy", fc="#6EE7B7", ec=TEAL, tc="#064E3B", fs=9.8, subfs=8.5)
    arrow(92.0, 36.8, 94.0, 40.2, label="↑2", lpos=(96.2, 38.5))

    arrow(49.0, 45.2, 89.0, 45.2, color=MID_BLUE, lw=1.4, ls="--", label="跳跃连接 Skip Concat（保留全分辨率亚像素相位）", lpos=(69.0, 47.8))
    arrow(53.9, 32.0, 82.8, 32.0, color=MID_BLUE, lw=1.3, ls="--")
    arrow(59.3, 22.3, 77.9, 22.3, color=MID_BLUE, lw=1.3, ls="--")

    ax.plot([27.1, 27.1, 96.9, 96.9], [39.1, 6.4, 6.4, 11.2], color="#334155", lw=1.5, ls="-.")
    arrow(96.9, 10.8, 96.9, 12.2, color="#334155", lw=1.5)
    ax.text(62.0, 4.0, "全局零初始化残差：ŷ = Bicubic(y_LR) + f_θ(Bicubic(y_LR))  （训练第 0 步严格等于 Bicubic 31.73 dB）",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#93C5FD"))

    fig.tight_layout()
    fig.savefig(OUT / "fig1_arch_backbone.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_ceiling():
    """Widened group spacing so 34.46 / 31.13 / 29.51 NEVER press adjacent bar edges + clean names."""
    shifts = np.array([0.2, 0.3, 0.5, 1.0])
    align_y = np.array([41.11, 37.69, 33.41, 27.94])
    enull = [40.65, 34.55, 31.27]
    comp_no_reg = [40.1, 34.4, 31.2]
    comp_03 = [35.7, 32.0, 29.5]
    ours_psnr = [34.46, 31.13, 29.51]

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Shift sensitivity
    ax[0].axhspan(34.4, 35.7, color="#FEF3C7", alpha=0.85, label="×2 经验参考带 (34.4–35.7 dB)")
    ax[0].plot(shifts, align_y, "o-", color=DEEP_BLUE, lw=2.4, ms=7.5, label="配准错位敏感度曲线")
    for sx, sy in zip(shifts, align_y):
        if sx == 1.0:
            ax[0].text(sx, sy + 0.70, f"{sy:.2f}", ha="center", fontsize=9.5, fontweight="bold", color=DEEP_BLUE)
        else:
            ax[0].text(sx + 0.025, sy + 0.50, f"{sy:.2f}", ha="left", fontsize=9.5, fontweight="bold", color=DEEP_BLUE)
    ax[0].axhline(34.46, ls="--", color=RED, lw=1.6, label="WaveSR 18.7M (34.46 dB)")
    ax[0].axhline(34.54, ls=":", color=TEAL, lw=1.7, label="WaveSR-L 41.2M (34.54 dB)")
    ax[0].axvspan(0.30, 0.50, color="#FEE2E2", alpha=0.45)
    ax[0].text(0.40, 26.2, "实拍残余错位带\n0.3–0.5 px", ha="center", fontsize=9.2, color=RED, fontweight="bold")
    ax[0].set_xlabel("亚像素位移残差 (px)")
    ax[0].set_ylabel("PSNR-Y (dB)")
    ax[0].set_title("配准误差敏感度：仅 0.3–0.5 px 即压低至参考带", fontweight="bold", color=DEEP_BLUE)
    ax[0].set_xlim(0.15, 1.08)
    ax[0].set_ylim(25.0, 43.5)
    ax[0].legend(fontsize=8.6, loc="upper right", framealpha=0.94)

    # Right: wide group spacing (1.40 spacing, w=0.22) so red diamond labels stay completely clear!
    x = np.arange(3) * 1.45
    w = 0.22
    ax[1].bar(x - w, enull, w, label="理想奈奎斯特带限", color="#93C5FD", edgecolor=DEEP_BLUE, linewidth=0.7)
    ax[1].bar(x, comp_no_reg, w, label="带宽 + 噪声 (未加错位)", color=MID_BLUE)
    ax[1].bar(x + w, comp_03, w, label="再叠加 0.3 px 移位模拟", color="#F59E0B")
    dx_pts = x + w + 0.17
    ax[1].scatter(dx_pts, ours_psnr, marker="D", s=66, color=RED, zorder=6, label="WaveSR 实测 (×2 / ×3 / ×4)")
    for i in range(3):
        ax[1].plot([x[i] + w, dx_pts[i]], [ours_psnr[i], ours_psnr[i]], color=RED, lw=1.0, ls=":", zorder=5)
        ax[1].text(x[i] - w, enull[i] + 0.4, f"{enull[i]:.1f}", ha="center", fontsize=8.8, color=DEEP_BLUE)
        ax[1].text(x[i], comp_no_reg[i] + 0.4, f"{comp_no_reg[i]:.1f}", ha="center", fontsize=8.8, color=MID_BLUE)
        ax[1].text(x[i] + w, comp_03[i] + 0.45, f"{comp_03[i]:.1f}", ha="center", fontsize=8.8, color="#B45309", fontweight="bold")
        ax[1].text(dx_pts[i] + 0.05, ours_psnr[i], f"{ours_psnr[i]:.2f}", ha="left", va="center", fontsize=9.1, color=RED, fontweight="bold")

    ax[1].set_xticks(x + 0.08)
    ax[1].set_xticklabels(["×2\n(落入参考带)", "×3\n(距 0.3px 参考 0.87 dB)", "×4\n(近 0.3px 参考)"], fontweight="bold", fontsize=9.4)
    ax[1].set_ylabel("PSNR-Y (dB)")
    ax[1].set_title("跨尺度误差参考带 vs WaveSR 实测", fontweight="bold", color=DEEP_BLUE)
    ax[1].set_xlim(-0.55, 3.88)
    ax[1].set_ylim(24.0, 44.5)
    ax[1].legend(fontsize=8.6, loc="upper right", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_ceiling_walls.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_diag_p03():
    """Dedicated P03 figure: Left = Radial Spectral Ratio (0.436), Right = Sub-pixel Shift Empirical Band (34.4-35.7 dB)."""
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.35))

    octaves = ["1/64–1/32", "1/32–1/16", "1/16–1/8", "1/8–1/4", "1/4–1/2\n(最高倍频程)"]
    ratios = [1.046, 1.017, 1.007, 0.870, 0.436]
    cols = [MID_BLUE, MID_BLUE, MID_BLUE, AMBER, RED]
    bars = ax[0].bar(octaves, ratios, color=cols, width=0.52)
    ax[0].axhline(1.0, ls="--", color="#334155", lw=1.1)
    for b, v in zip(bars, ratios):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=9.6, fontweight="bold",
                   color=(RED if v < 0.6 else "#1E293B"))
    ax[0].set_ylabel("径向功率谱比 (重建 / 真值)")
    ax[0].set_title("径向频谱诊断：缺口锁死在最高倍频程 (0.436)", fontweight="bold", color=DEEP_BLUE)
    ax[0].set_ylim(0, 1.50)
    ax[0].text(0.45, 0.96,
               "分区域高频比 / 相关 / 最优线性增益 a*:\n"
               "• 平坦区: 0.212 / +0.118 / a*=0.26 (噪控正常)\n"
               "• 边缘区: 0.626 / +0.642 / a*=0.81\n"
               "• 纹理区: 0.500 / +0.608 / a*=0.86 (信息缺失≠不锐)",
               transform=ax[0].transAxes, ha="left", va="top", fontsize=8.3,
               bbox=dict(boxstyle="round,pad=0.38", fc="#FFF7ED", ec="#FDBA74"))

    shifts = np.array([0.2, 0.3, 0.5, 1.0])
    align_y = np.array([41.11, 37.69, 33.41, 27.94])
    ax[1].axhspan(34.4, 35.7, color="#FEF3C7", alpha=0.88, label="×2 经验参考带 (34.4–35.7 dB)")
    ax[1].plot(shifts, align_y, "o-", color=DEEP_BLUE, lw=2.5, ms=7.8, label="斑块配准错位敏感度（噪声仅 49.05 dB）")
    for sx, sy in zip(shifts, align_y):
        if sx == 1.0:
            ax[1].text(sx, sy + 0.72, f"{sy:.2f}", ha="center", fontsize=9.5, fontweight="bold", color=DEEP_BLUE)
        else:
            ax[1].text(sx + 0.028, sy + 0.50, f"{sy:.2f}", ha="left", fontsize=9.5, fontweight="bold", color=DEEP_BLUE)
    ax[1].axhline(34.46, ls="--", color=RED, lw=1.7, label="WaveSR 18.7M 实测 (34.46 dB)")
    ax[1].axhline(34.54, ls=":", color=TEAL, lw=1.8, label="WaveSR-L 41.2M 实测 (34.54 dB)")
    ax[1].axvspan(0.30, 0.50, color="#FEE2E2", alpha=0.48)
    ax[1].text(0.40, 26.2, "实拍斑块残余错位带\n0.3–0.5 px (8×8 网格 0.476 px)", ha="center", fontsize=8.8, color=RED, fontweight="bold")
    ax[1].set_xlabel("亚像素位移残差 (px)")
    ax[1].set_ylabel("PSNR-Y (dB)")
    ax[1].set_title("配准敏感度诊断：0.3–0.4 px 错位决定参考带", fontweight="bold", color=DEEP_BLUE)
    ax[1].set_xlim(0.15, 1.08)
    ax[1].set_ylim(25.0, 43.5)
    ax[1].legend(fontsize=8.4, loc="upper right", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT / "fig_diag_p03.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_official_ladder():
    """7 external baselines + U-Net baseline + WaveSR, zero internal codenames."""
    models = [
        "Bicubic ×2 (插值下限)",
        "EDSR-baseline (1.37M)",
        "HAT-L (40.7M, 提前早停)",
        "VDSR (0.59M)",
        "RCAN (15.44M)",
        "RDN-B (22.12M)",
        "SRFormer (10.40M)",
        "SwinIR-classical† (11.75M)",
        "U-Net 基线 (18.67M, 常规配方)",
        "WaveSR 无投影* (18.67M)",
        "WaveSR 主模型* (18.67M, +WD-DCP)",
        "WaveSR-L 扩展版‡ (41.19M)",
    ]
    psnr = [31.73, 33.53, 33.59, 33.68, 33.85, 33.98, 34.00, 34.02, 34.17, 34.41, 34.46, 34.54]
    ssim = [0.8876, 0.9155, 0.9173, 0.9176, 0.9208, 0.9227, 0.9245, 0.9230, 0.9253, 0.9285, 0.9284, 0.9294]
    colors = ["#94A3B8"] + ["#64748B"] * 7 + [LIGHT_BLUE, MID_BLUE, DEEP_BLUE, TEAL]

    fig, ax = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    y = np.arange(len(models))
    ax[0].barh(y, psnr, color=colors, height=0.66)
    ax[0].set_xlim(31.2, 35.35)
    ax[0].set_ylim(-0.7, len(models) + 0.55)
    ax[0].set_xlabel("PSNR-Y (dB) ↑")
    ax[0].set_title("同协议 7 大外部基线 + 自研阶梯 (+TTA)", fontweight="bold", color=DEEP_BLUE)
    ax[0].axvline(34.40, ls="--", color=RED, lw=1.2, alpha=0.85)
    ax[0].text(34.40, len(models) - 0.15, "×2 经验参考下界 34.4 dB ↓", fontsize=8.8, color=RED,
               fontweight="bold", ha="center", va="bottom",
               bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", lw=0.8))

    for i, v in enumerate(psnr):
        fw = "bold" if i >= 8 else "normal"
        col = DEEP_BLUE if i >= 8 else "#334155"
        ax[0].text(v + 0.06, i, f"{v:.2f}", va="center", fontsize=9.2, fontweight=fw, color=col,
                   bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.80) if i == 8 else None)

    ax[1].barh(y, ssim, color=colors, height=0.66)
    ax[1].set_xlim(0.880, 0.938)
    ax[1].set_xlabel("SSIM-Y ↑")
    ax[1].set_title("结构保真度 SSIM-Y 对比", fontweight="bold", color=DEEP_BLUE)
    for i, v in enumerate(ssim):
        fw = "bold" if i >= 8 else "normal"
        col = DEEP_BLUE if i >= 8 else "#334155"
        ax[1].text(v + 0.0008, i, f"{v:.4f}", va="center", fontsize=9.2, fontweight=fw, color=col)

    ax[0].set_yticks(y)
    ax[0].set_yticklabels(models, fontsize=9.5)
    for idx in [8, 9, 10, 11]:
        ax[0].get_yticklabels()[idx].set_fontweight("bold")
        ax[0].get_yticklabels()[idx].set_color(DEEP_BLUE)

    fig.text(0.51, 0.005, "注：† SwinIR 1.06M 样本早停   * 含 3.2M 退化预训练 + 1.28M 真实微调   ‡ 41.2M 零预训练 + 2.88M 真实样本 + 光学条件输入",
             ha="center", fontsize=8.7, color="#475569")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT / "fig3_official_ladder.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_ablation_mfu():
    """Traceable ablations + Capacity saturation vs MFU (clean academic labels)."""
    factors = [
        "Stride-2 → Stride-1\n(同 64 通道: 33.56→34.11)",
        "预训练 + Haar λ8 组合\n(34.11 → 34.28)",
        "Muon 优化器 vs AdamW\n(零预训练同配方: 34.24→34.39)",
        "Haar 高频损失 λ5 vs L1\n(零预训练同配方: 34.11→34.24)",
        "8 重几何自集成 (TTA)\n(34.31 → 34.41)",
        "BSRGAN 退化预训练\n(34.11 → 34.20)",
        "小波投影 WD-DCP (η=0.12)\n(WaveSR: 34.31→34.38)",
        "通道扩容 宽 64 → 宽 128\n(18.7M→72.5M: 34.11→34.16)",
        "4 向循环平移集成\n(34.29→34.31, MUSIQ 56.02)",
    ]
    deltas = [0.55, 0.17, 0.15, 0.13, 0.10, 0.09, 0.07, 0.05, 0.02]
    fcols = [DEEP_BLUE, MID_BLUE, MID_BLUE, TEAL, SLATE, SLATE, TEAL, "#94A3B8", RED]

    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.65))
    y = np.arange(len(factors))[::-1]
    ax[0].barh(y, deltas, color=fcols, height=0.62)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(factors, fontsize=8.8)
    ax[0].set_xlabel("同配方对照实测增益 ΔPSNR-Y (dB)")
    ax[0].set_title("可溯源消融阶梯（机制设计远胜盲目扩参）", fontweight="bold", color=DEEP_BLUE)
    ax[0].set_xlim(0, 0.65)
    for yi, dv in zip(y, deltas):
        ax[0].text(dv + 0.012, yi, f"+{dv:.2f}", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")

    psnr_cap = [33.945, 34.007, 33.995, 34.108, 34.156]
    mfu_cap = [9.3, 11.5, 14.1, 20.0, 34.7]
    labels = ["宽32\n5.0M", "宽40\n7.6M", "宽48\n10.7M", "宽64\n18.7M", "宽128\n72.5M"]

    ax2 = ax[1].twinx()
    l1 = ax[1].plot(range(5), psnr_cap, "o-", color=DEEP_BLUE, lw=2.4, ms=7.5, label="零预训练 PSNR-Y (dB)")
    l2 = ax2.plot(range(5), mfu_cap, "s--", color=AMBER, lw=2.1, ms=6.5, label="RTX 4090 MFU (训练口径 %)")

    ax[1].scatter([3.35], [33.763], marker="x", s=95, color=RED, zorder=6, label="DiT-S (34M, 33.76 dB)")
    ax[1].text(3.35, 33.79, "DiT-S (34M)\n33.76 dB", ha="center", va="bottom", fontsize=8.8, color=RED, fontweight="bold")
    ax[1].annotate("18.7M→72.5M 仅 +0.05 dB\n(5.0M→72.5M 累计 +0.21 dB)", xy=(4, 34.156), xytext=(1.95, 34.215),
                   arrowprops=dict(arrowstyle="->", color=DEEP_BLUE, lw=1.2), fontsize=8.8, color=DEEP_BLUE, fontweight="bold")
    for i, (py, my) in enumerate(zip(psnr_cap, mfu_cap)):
        ax[1].text(i, py - 0.048, f"{py:.2f}", ha="center", fontsize=8.8, color=DEEP_BLUE)
        ax2.text(i, my + 1.6, f"{my:.1f}%", ha="center", fontsize=8.8, color="#B45309")

    ax[1].set_xticks(range(5))
    ax[1].set_xticklabels(labels, fontsize=9.2)
    ax[1].set_ylabel("PSNR-Y (dB)", color=DEEP_BLUE)
    ax2.set_ylabel("RTX 4090 MFU (%)", color="#B45309")
    ax[1].set_ylim(33.70, 34.31)
    ax2.set_ylim(0, 42)
    ax[1].set_title("容量饱和 (5M→72.5M) vs 4090 MFU 跃升 (3.7×)", fontweight="bold", color=DEEP_BLUE)
    lines = l1 + l2
    labs = [l.get_label() for l in lines] + ["DiT-S (34M, 33.76 dB)"]
    handles = lines + [ax[1].collections[0]]
    ax[1].legend(handles, labs, fontsize=8.4, loc="upper left")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_ablation_mfu.png", bbox_inches="tight")
    plt.close(fig)


def _draw_pd_zoom_axes(ax0):
    """Shared helper to draw the Perception-Distortion zoom plot (washed of all codenames)."""
    macro_pts = [
        ("Bicubic ×2", 31.73, 39.40, SLATE, (32.05, 39.2), False),
        ("线性锐化检验", 33.92, 57.28, AMBER, (31.2, 59.1), True),
        ("潜空间\n流匹配", 28.36, 50.12, RED, (28.36, 47.0), False),
        ("RealESRGAN (GAN)", 29.53, 61.03, RED, (29.8, 61.2), False),
    ]
    cluster_pts = [
        ("SwinIR-classical", 33.97, 54.59, SLATE, (33.86, 54.44)),
        ("U-Net 基线", 34.03, 54.96, LIGHT_BLUE, (33.86, 54.88)),
        ("U-Net (零预训练)", 34.11, 55.22, LIGHT_BLUE, (33.86, 55.34)),
        ("WaveSR (无投影)", 34.31, 56.02, MID_BLUE, (33.90, 55.90)),
        ("WaveSR (+TTA)", 34.41, 55.96, DEEP_BLUE, (34.33, 56.24)),
        ("WaveSR-L (无投影)", 34.37, 56.14, "#7C3AED", (33.98, 56.25)),
        ("WaveSR (+WD-DCP+TTA)", 34.46, 55.44, TEAL, (33.98, 55.56)),
        ("WaveSR-L (+WD-DCP+TTA)", 34.54, 55.52, TEAL, (34.26, 54.68)),
    ]

    for name, px, py, col, tpos, arr in macro_pts:
        ax0.scatter(px, py, s=55, c=col, marker="o", zorder=4)
        ap = dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7) if arr else None
        ax0.annotate(name, (px, py), xytext=tpos, fontsize=8.4, color=col, arrowprops=ap,
                     fontweight="bold" if col == AMBER else "normal")

    for name, px, py, col, _ in cluster_pts:
        mk = "D" if ("WaveSR" in name) else "o"
        ax0.scatter(px, py, s=42 if mk == "D" else 30, c=col, marker=mk, zorder=4)

    ax0.axhline(58.24, ls="--", color="#16A34A", lw=1.2)
    ax0.text(28.05, 58.65, "真实高分参考: MUSIQ=58.24", fontsize=8.3, color="#15803D", fontweight="bold")
    ax0.annotate("", xy=(29.75, 60.55), xytext=(33.4, 56.8),
                 arrowprops=dict(arrowstyle="->", color=RED, ls="--", lw=1.2))
    ax0.text(31.3, 55.8, "感知—失真权衡", fontsize=8.4, color=RED, fontweight="bold")

    rect = Rectangle((33.85, 54.2), 0.80, 2.25, linewidth=1.2, edgecolor=DEEP_BLUE, facecolor="none", ls="--")
    ax0.add_patch(rect)

    axins = ax0.inset_axes([0.15, 0.21, 0.56, 0.43])
    axins.set_xlim(33.84, 34.64)
    axins.set_ylim(54.30, 56.45)
    axins.set_facecolor("#F8FAFC")
    for name, px, py, col, tpos in cluster_pts:
        mk = "D" if ("WaveSR" in name) else "o"
        sz = 46 if mk == "D" else 34
        axins.scatter(px, py, s=sz, c=col, marker=mk, zorder=5)
        axins.annotate(name, (px, py), xytext=tpos, textcoords="data", fontsize=6.9, color=col,
                       fontweight=("bold" if mk == "D" else "normal"),
                       arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75))
    axins.tick_params(labelsize=7.2)
    axins.grid(True, alpha=0.25, ls="--")
    axins.set_title("高保真簇局部放大 (33.85–34.64 dB)", fontsize=7.8, fontweight="bold", color=DEEP_BLUE, pad=2)
    ax0.annotate("", xy=(33.85, 54.20), xytext=(32.15, 48.0),
                 arrowprops=dict(arrowstyle="->", color=DEEP_BLUE, lw=0.9, ls=":"))

    ax0.set_xlabel("PSNR-Y (dB) ↑ [保真轴]")
    ax0.set_ylabel("MUSIQ ↑ [无参考画质轴]")
    ax0.set_title("RealSR ×2 感知—失真前沿与工作点分布", fontweight="bold", color=DEEP_BLUE)
    ax0.set_xlim(27.8, 35.6)
    ax0.set_ylim(38.0, 63.8)


def make_fig5_and_pd_zoom():
    """Save combined fig5_tradeoff_wddcp.png (for Report) AND standalone fig_pd_zoom.png (for PPT P07)."""
    # Combined report figure
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.7))
    _draw_pd_zoom_axes(ax[0])

    etas = [0.00, 0.05, 0.10, 0.12, 0.15, 0.20]
    psnr_eta = [34.3096, 34.3586, 34.3862, 34.3800, 34.3916, 34.3751]
    ssim_eta = [0.9277, 0.9278, 0.9276, 0.9277, 0.9272, 0.9267]

    ax2 = ax[1].twinx()
    l1 = ax[1].plot(etas, psnr_eta, "o-", color=DEEP_BLUE, lw=2.3, ms=7, label="单次前向 PSNR-Y (dB)")
    l2 = ax2.plot(etas, ssim_eta, "s--", color=TEAL, lw=1.9, ms=6, label="SSIM-Y")
    ax[1].scatter([0.12], [34.4632], marker="*", s=140, color=RED, zorder=6, label="WD-DCP + TTA (34.4632, DISTS 0.1138)")
    ax[1].text(0.125, 34.458, "34.4632 (+TTA)\nDISTS: 0.1162→0.1138", fontsize=8.8, color=RED, fontweight="bold")
    for ex, ey in zip(etas, psnr_eta):
        dy = 0.009 if ex == 0.15 else -0.013
        ax[1].text(ex, ey + dy, f"{ey:.3f}", ha="center", fontsize=8.4, color=DEEP_BLUE)

    ax[1].set_xlabel("投影步长 η（α_HF = 0，测试集灵敏度扫描）")
    ax[1].set_ylabel("PSNR-Y (dB)", color=DEEP_BLUE)
    ax2.set_ylabel("SSIM-Y", color=TEAL)
    ax[1].set_ylim(34.28, 34.49)
    ax2.set_ylim(0.9255, 0.9290)
    ax[1].set_title("免训练 WD-DCP 步长 η 扫描与 +TTA 组合", fontweight="bold", color=DEEP_BLUE)
    lines = l1 + l2 + [ax[1].collections[0]]
    ax[1].legend(lines, [l.get_label() for l in lines], fontsize=8.2, loc="lower right")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_tradeoff_wddcp.png", bbox_inches="tight")
    plt.close(fig)

    # Standalone PD Zoom for PPT P07 Right half
    fig_z, ax_z = plt.subplots(figsize=(6.1, 4.5))
    _draw_pd_zoom_axes(ax_z)
    fig_z.tight_layout()
    fig_z.savefig(OUT / "fig_pd_zoom.png", bbox_inches="tight")
    plt.close(fig_z)


def make_fig6_diagnostics():
    """Clean spectral & patchy residual diagnostic chart (zero internal codenames)."""
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.6))

    octaves = ["1/64–1/32", "1/32–1/16", "1/16–1/8", "1/8–1/4", "1/4–1/2\n(最高倍频程)"]
    ratios = [1.046, 1.017, 1.007, 0.870, 0.436]
    cols = [MID_BLUE, MID_BLUE, MID_BLUE, AMBER, RED]
    bars = ax[0].bar(octaves, ratios, color=cols, width=0.54)
    ax[0].axhline(1.0, ls="--", color="#334155", lw=1.1)
    for b, v in zip(bars, ratios):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold",
                   color=(RED if v < 0.6 else "#1E293B"))
    ax[0].set_ylabel("径向功率谱比 (重建 / 真值)")
    ax[0].set_title("径向频谱诊断：缺口集中在最高倍频程 (0.436)", fontweight="bold", color=DEEP_BLUE)
    ax[0].set_ylim(0, 1.52)
    ax[0].text(0.45, 0.97,
               "分区域高频子带 (能量比 / 相关 / 最优增益 a*):\n"
               "• 平坦区: 0.212 / +0.118 / a*=0.26 (噪控正常)\n"
               "• 边缘区: 0.626 / +0.642 / a*=0.81\n"
               "• 纹理区: 0.500 / +0.608 / a*=0.86 (细节缺失)",
               transform=ax[0].transAxes, ha="left", va="top", fontsize=8.3,
               bbox=dict(boxstyle="round,pad=0.38", fc="#FFF7ED", ec="#FDBA74"))

    labels = ["Canon 4×4\n(n=40)", "Nikon 4×4\n(n=40)", "8×8 加密网格\n(n=20, 均值)"]
    dev_px = [0.2839, 0.2316, 0.4765]
    noise_mult = [16.1, 13.1, 27.3]
    x = np.arange(3)
    ax[1].bar(x, dev_px, width=0.46, color=[MID_BLUE, LIGHT_BLUE, RED])
    for i, (v, nm) in enumerate(zip(dev_px, noise_mult)):
        ax[1].text(i, v + 0.015, f"{v:.3f} px\n({nm:.1f}× 噪声)", ha="center", fontsize=9.2, fontweight="bold",
                   color=(RED if i == 2 else DEEP_BLUE))
    ax[1].axhline(0.0177, ls=":", color=TEAL, lw=1.5, label="估计器精度 (RMSE=0.018 px)")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labels, fontsize=9.5)
    ax[1].set_ylabel("偏离全局位移残差 (px)")
    ax[1].set_title("加密网格几何诊断：偏差翻倍 → 非平滑斑块残差", fontweight="bold", color=DEEP_BLUE)
    ax[1].set_ylim(0, 0.62)
    ax[1].legend(fontsize=8.8, loc="upper left")
    ax[1].text(0.03, 0.84,
               "径向斜率 t 统计量:\n"
               "• 4×4: Canon +2.29, Nikon +2.27\n"
               "• 8×8: t = -0.56 (变号不显著)\n"
               "-> 非平滑径向畸变，低维场失效",
               transform=ax[1].transAxes, va="top", fontsize=8.4,
               bbox=dict(boxstyle="round,pad=0.38", fc="#F0F5FC", ec="#93C5FD"))

    fig.tight_layout()
    fig.savefig(OUT / "fig6_spectral_geometry_diag.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_negative_bars():
    """Washed horizontal bar comparison of falsified/stopped negative branches vs WaveSR & Bicubic."""
    arms = [
        "高频流匹配残差 (强噪声)",
        "像素流匹配 (DiT-S, 16步)",
        "潜空间流匹配 (40步)",
        "通用 GAN 超分 (RealESRGAN)",
        "高频流匹配残差 (弱噪声)",
        "潜空间直接回归 (<Bicubic)",
        "Mamba-S2 (等 328k 样本)",
        "Mamba-S2 (4.7× 1.54M 样本)",
        "双路小波拆频网络",
        "WaveSR 完整回归 (参考)",
    ]
    vals = [23.19, 26.79, 28.36, 29.53, 31.07, 31.12, 31.68, 33.42, 33.85, 34.46]
    cols = [RED, RED, RED, AMBER, RED, AMBER, SLATE, SLATE, MID_BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    y = np.arange(len(arms))
    ax.barh(y, vals, color=cols, height=0.62)
    ax.axvline(31.73, ls=":", color="#475569", lw=1.4, label="Bicubic ×2 (31.73 dB)")
    ax.axvline(34.46, ls="--", color=TEAL, lw=1.4, label="WaveSR 完整回归 (34.46 dB)")

    for i, v in enumerate(vals):
        delta = v - 34.46
        txt = f"{v:.2f}" if i == len(vals) - 1 else f"{v:.2f} ({delta:+.2f})"
        ax.text(v + 0.18, i, txt, va="center", fontsize=9.2, zorder=5,
                fontweight=("bold" if i == len(vals) - 1 else "normal"),
                color=(TEAL if i == len(vals) - 1 else "#1E293B"),
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))

    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=9.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(TEAL)
    ax.set_xlim(21.5, 38.4)
    ax.set_xlabel("RealSR V3 ×2 测试集 PSNR-Y (dB) ↑")
    ax.set_title("已证伪负面路线实测定量落差（相对 WaveSR 回归主线）", fontweight="bold", color=DEEP_BLUE)
    ax.legend(fontsize=8.6, loc="lower right", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(OUT / "fig_negative_bars.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_backbone()
    make_fig2_ceiling()
    make_fig_diag_p03()
    make_fig3_official_ladder()
    make_fig4_ablation_mfu()
    make_fig5_and_pd_zoom()
    make_fig6_diagnostics()
    make_fig_negative_bars()
    print("Regenerated all clean academic figures in", OUT)
