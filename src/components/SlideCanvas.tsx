import React from 'react';
import {
  FOUR_PILLARS,
  OFFICIAL_LADDER,
  TEAM_MEMBERS,
  type SlideMeta,
} from '../data/slidesData';
import { formatClock, type PacingEntry } from '../lib/deck';
import { ChartRenderer } from './charts';

interface SlideCanvasProps {
  slide: SlideMeta;
  timing?: PacingEntry;
  totalMain: number;
  onJumpSlide?: (index: number) => void;
}

const ACCENT_TEXT: Record<SlideMeta['accent'], string> = {
  navy: 'text-[#143A73]',
  teal: 'text-[#0D6E68]',
  crimson: 'text-[#C42B22]',
  amber: 'text-[#B45309]',
};

const ACCENT_BAR: Record<SlideMeta['accent'], string> = {
  navy: 'bg-[#143A73]',
  teal: 'bg-[#0D6E68]',
  crimson: 'bg-[#C42B22]',
  amber: 'bg-[#B45309]',
};

const INFRA_ROWS = [
  {
    module: '零拷贝数据管线',
    spec: '31.23 GB memmap · 4,562 张 / 21 s',
    impact: '84 → 258 samples/s (3.1×)',
    note: '配合 torch.set_num_threads(1) 根除 288 线程 OMP 抢核与解码抖动',
  },
  {
    module: '显存吞吐拐点选批',
    spec: 'RTX 4090 48 GB · ≤ 40 GB 预算',
    impact: 'WaveSR b64 233 img/s (7.4× DiT)',
    note: '按实测峰值显存匹配批大小；b128 (34.7% MFU) 验证卷积硬件潜力',
  },
  {
    module: 'tiling_gate 烧卡门禁',
    spec: '合成图块边界 45–59 dB 校验',
    impact: '0 报错跑完 8/8 重训基线',
    note: '当场拦下 HAT win16 边缘 72 崩溃、变量遮蔽及 3 处 −9 dB 硬编码残差',
  },
  {
    module: '审计与幂等编排',
    spec: 'tmux + setsid + wait_gpu (<2 GB)',
    impact: '156 份 A-strict 全量可复现',
    note: 'eval.json 幂等 SKIP；全量回审 args.json 堵住默认 --batch 8 陷阱',
  },
];

export const SlideCanvas: React.FC<SlideCanvasProps> = ({
  slide,
  timing,
  totalMain,
  onJumpSlide,
}) => {
  const clockLabel =
    timing && !slide.isAppendix
      ? `${formatClock(timing.startSec)}–${formatClock(timing.endSec)} · ${slide.durationSec}s`
      : 'Q&A 按需调用';

  const pageLabel = slide.isAppendix
    ? `附录 ${slide.code}`
    : `${slide.code} / ${String(totalMain).padStart(2, '0')}`;

  // =========================================================================
  // P01 · COVER (WaveSR：回归二维物理逆问题 + 四大支柱总览)
  // =========================================================================
  if (slide.id === 'cover') {
    const kpis = [
      {
        value: '34.41',
        unit: 'dB',
        label: 'WaveSR 正式主结果（无投影+TTA）',
        sub: '87/100 逐图胜 SwinIR · p = 1.31×10⁻¹⁴',
        color: 'text-[#143A73]',
      },
      {
        value: '34.46',
        unit: 'dB',
        label: '探索性低频一致（+WD-DCP）',
        sub: '高频增量 0.000000 · η=0.12 平坦平台',
        color: 'text-[#0D6E68]',
      },
      {
        value: '+0.55',
        unit: 'dB',
        label: 'Stride-1 保相位（不增参数）',
        sub: '胜过四倍扩参 18.7M→72.5M (+0.05 dB)',
        color: 'text-[#143A73]',
      },
      {
        value: '7.4×',
        unit: '',
        label: 'WaveSR b64 相对 DiT 训练吞吐',
        sub: '233 vs 31.7 img/s · 5M U-Net 反超 34M DiT',
        color: 'text-[#0D6E68]',
      },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-9 py-6 lg:px-12 lg:py-8"
      >
        <div className="absolute inset-x-0 top-0 h-[4px] bg-[#143A73]" />

        {/* Header Strip */}
        <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3 text-[12px] lg:text-[13px] font-semibold text-[#475569]">
          <span className="text-[#143A73] tracking-[0.04em]">
            RealSR V3 ×2 · 空间—频域归纳偏置研究 · 5 分钟论文汇报
          </span>
          <span className="font-mono-code tabular-nums text-[#475569]">
            {clockLabel} · <strong className="text-[#0F172A]">{pageLabel}</strong>
          </span>
        </div>

        {/* Main 12-col Asymmetric Spread */}
        <div className="grid grid-cols-12 gap-8 lg:gap-10 items-center my-auto py-2">
          {/* Left 8 cols: Title + Central Thesis + 4 Scientific Pillars */}
          <div className="col-span-8 flex flex-col justify-center pr-2">
            <p className="text-[12px] lg:text-[13px] font-bold tracking-[0.06em] text-[#0D6E68] mb-2">
              物理问题诊断 → 归纳偏置推导 → 架构设计 → 受控实验 → 硬件实证
            </p>
            <h1 className="font-hei-display text-[32px] lg:text-[40px] font-extrabold leading-[1.2] tracking-tight text-[#0F172A]">
              {slide.title}
            </h1>

            <div className="my-4 py-3 border-y border-[#CBD5E1] bg-[#F8FAFC] px-4">
              <p className="font-hei-display text-[16px] lg:text-[18.5px] font-bold leading-[1.45] text-[#143A73]">
                总论点：真实超分是二维物理逆问题。{slide.quote}
              </p>
            </div>

            {/* 4 Pillars Grid */}
            <div className="mt-2 grid grid-cols-2 gap-x-6 gap-y-3.5 pt-2">
              {FOUR_PILLARS.map((p) => {
                const col = ACCENT_TEXT[p.accent];
                return (
                  <div key={p.num} className="border-l-2 border-[#CBD5E1] pl-3">
                    <div className="flex items-baseline gap-1.5">
                      <span className={`font-mono-code text-[11.5px] font-extrabold ${col}`}>
                        {p.num}
                      </span>
                      <span className={`font-hei-display text-[13.5px] lg:text-[14.5px] font-extrabold ${col}`}>
                        {p.pillar}
                      </span>
                    </div>
                    <div className="text-[11.5px] lg:text-[12px] leading-[1.42] text-[#334155] font-medium mt-0.5">
                      {p.conclusion}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right 4 cols: Stratified KPI Rail */}
          <div className="col-span-4 border-l border-[#CBD5E1] pl-7 lg:pl-8 flex flex-col justify-center divide-y divide-[#E2E8F0]">
            {kpis.map((kpi) => (
              <div key={kpi.label} className="py-3 first:pt-0 last:pb-0">
                <div className="flex items-baseline gap-1.5">
                  <span className={`font-mono-code tabular-nums text-[26px] lg:text-[31px] font-bold tracking-tight ${kpi.color}`}>
                    {kpi.value}
                  </span>
                  {kpi.unit && (
                    <span className="font-mono-code text-[13px] lg:text-[14px] font-bold text-[#475569]">
                      {kpi.unit}
                    </span>
                  )}
                </div>
                <div className="text-[12.5px] lg:text-[13.5px] font-bold text-[#0F172A] mt-0.5">
                  {kpi.label}
                </div>
                <div className="font-mono-code text-[11px] lg:text-[11.5px] text-[#475569] mt-0.5 tabular-nums">
                  {kpi.sub}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom Attribution Strip */}
        <div className="flex items-center justify-between border-t border-[#E2E8F0] pt-3 text-[12px] lg:text-[13px] text-[#475569]">
          <span className="font-semibold text-[#0F172A]">
            汇报团队：肖阳 · 谢志得 · 曲泽阳 · 房天乐
          </span>
          <span className="font-mono-code tabular-nums">
            RTX 4090 48 GB · RealSR V3 (390 / 16 / 100) · Commit fa57004
          </span>
        </div>
      </div>
    );
  }

  // =========================================================================
  // P09 · REAL VISUAL COMPARISON (Honest Plate + Per-Image Statistics)
  // =========================================================================
  if (slide.id === 'visual_comparison') {
    const patchStats = [
      { scene: 'Canon_003 · 菜单细字', gain: '+2.40 dB RGB', note: '笔画断裂与阶梯锯齿明显收敛' },
      { scene: 'Canon_019 · 树梢松针', gain: '+2.24 dB RGB', note: '细密高频针叶轮廓清晰分离' },
      { scene: 'Nikon_003 · 金属栅栏', gain: '+1.61 dB RGB', note: '规则周期边缘振铃大幅抑制' },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#0D6E68]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-2.5 grid grid-cols-12 gap-5 items-stretch">
          {/* Left 7 cols: Real 144x144 photographic comparison plate */}
          <figure className="col-span-7 bg-white border border-[#CBD5E1] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig8_visual_comparison.png"
                alt="RealSR 三组典型高频边缘 144×144 实拍放大对比"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E2E8F0] text-[11px] leading-snug text-[#475569]">
              <strong className="text-[#0F172A]">图 9 · RealSR 144×144 实拍放大对比：</strong>
              在 Canon 菜单细字、树梢松针与 Nikon 金属栅栏三组典型高频边缘上，残差卷积显著收敛 Bicubic 阶梯锯齿与过冲振铃。
            </figcaption>
          </figure>

          {/* Right 5 cols: Quantitative per-scene & whole-test-set verification */}
          <div className="col-span-5 flex flex-col justify-between gap-3">
            <div className="bg-[#F8FAFC] border border-[#CBD5E1] px-4 py-3">
              <div className="text-[12px] font-bold text-[#0D6E68] mb-2">
                三类典型高频边缘局部定量改善
              </div>
              <div className="divide-y divide-[#E2E8F0]">
                {patchStats.map((p) => (
                  <div key={p.scene} className="py-2 first:pt-0 last:pb-0">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[12.5px] font-bold text-[#0F172A]">{p.scene}</span>
                      <span className="font-mono-code text-[12px] font-extrabold text-[#0D6E68]">
                        {p.gain}
                      </span>
                    </div>
                    <div className="text-[11.5px] text-[#475569] mt-0.5">{p.note}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-[#EFF6FF] border border-[#93C5FD] px-4 py-3">
              <div className="text-[12px] font-bold text-[#143A73] mb-1.5">
                全测试集 100 对逐图稳健性实证（Canon + Nikon）
              </div>
              <div className="grid grid-cols-2 gap-3 mt-2">
                <div>
                  <div className="font-mono-code text-[22px] font-extrabold text-[#143A73]">
                    87 / 100
                  </div>
                  <div className="text-[11px] font-semibold text-[#1E3A8A]">
                    WaveSR (34.41) 胜 SwinIR
                  </div>
                  <div className="font-mono-code text-[10.5px] text-[#475569]">
                    Wilcoxon p = 1.31×10⁻¹⁴
                  </div>
                </div>
                <div>
                  <div className="font-mono-code text-[22px] font-extrabold text-[#0D6E68]">
                    0.1135
                  </div>
                  <div className="text-[11px] font-semibold text-[#115E59]">
                    全参考感知失真 DISTS 下降
                  </div>
                  <div className="font-mono-code text-[10.5px] text-[#475569]">
                    较基准 0.1162 降低 2.3%
                  </div>
                </div>
              </div>
            </div>

            <div className="bg-white border border-[#E2E8F0] px-4 py-2.5 text-[11px] leading-[1.48] text-[#475569]">
              <strong className="text-[#0F172A]">感知指标审慎说明：</strong>
              实测 GT 原图 MANIQA 仅 <span className="font-mono-code font-bold text-[#0F172A]">0.3273</span>（低于多数模型），因此正文以保真 PSNR/SSIM 与全参考 DISTS 为核心判据。
            </div>
          </div>
        </div>

        <SlideTakeawayRail takeaways={slide.keyTakeaways} accent={slide.accent} />
      </div>
    );
  }

  // =========================================================================
  // P10 · CONCLUSION (四大技术发现 — Concise Scientific Closing)
  // =========================================================================
  if (slide.id === 'conclusion') {
    const discoveries = [
      {
        num: '01',
        title: '正确的感受野',
        pillar: 'Attention is not all you need',
        color: 'text-[#143A73]',
        border: 'border-[#143A73]',
        summary:
          'Convolution for Precision, Attention for Context。浅层 3×3 卷积守空间精度，深层 L3/L4 放注意力令两两交互降 16–256×；5M U-Net (33.94) 反超 34M DiT-S (33.76)。',
      },
      {
        num: '02',
        title: '正确的空间归纳偏置',
        pillar: 'Inductive bias over brute-force scaling',
        color: 'text-[#143A73]',
        border: 'border-[#143A73]',
        summary:
          '全分辨率 Stride-1 入口配合零初始化残差，保相位一步获 +0.55 dB；而四倍扩参（18.7M→72.5M）仅增 +0.05 dB，印证有限数据下结构设计优先于盲目扩参。',
      },
      {
        num: '03',
        title: '正确的频域分工',
        pillar: 'Space to U-Net, Frequency to Haar',
        color: 'text-[#0D6E68]',
        border: 'border-[#0D6E68]',
        summary:
          '空间骨干统一重建、绝不拆网（34.31 vs 双路 33.85）；训练端 Haar 高频监督剔除 LL，推理端探索性 WD-DCP 冻结高频（0.000000）仅纠低频，正式主结果达 34.41 dB。',
      },
      {
        num: '04',
        title: '正确的二维计算结构',
        pillar: 'Mamba Out!',
        color: 'text-[#C42B22]',
        border: 'border-[#C42B22]',
        summary:
          '一维光栅割裂二维邻域，Mamba 喂至 4.7× 样本（33.42）仍输 0.59M 经典卷积 VDSR（33.68）；1:2:4:4 多尺度卷积在任务与硬件上双重对齐，达 7.4× DiT 训练吞吐。',
      },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-9 py-6 lg:px-12 lg:py-8"
      >
        <div className="absolute inset-x-0 top-0 h-[4px] bg-[#143A73]" />

        <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3 text-[12px] lg:text-[13px] font-semibold text-[#475569]">
          <span className="text-[#143A73]">{slide.section}</span>
          <span className="font-mono-code tabular-nums">
            {clockLabel} · <strong className="text-[#0F172A]">{pageLabel}</strong>
          </span>
        </div>

        <div className="my-auto flex flex-col gap-5">
          <div>
            <h2 className="font-hei-display text-[28px] lg:text-[34px] font-extrabold leading-snug text-[#0F172A]">
              {slide.title}
            </h2>
            <div className="mt-3 py-2.5 px-4 border-y border-[#CBD5E1] bg-[#F8FAFC]">
              <p className="font-hei-display text-[16px] lg:text-[19px] font-bold text-[#143A73]">
                「{slide.quote}」
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-5">
            {discoveries.map((d) => (
              <div
                key={d.num}
                className={`border-l-4 ${d.border} bg-[#F8FAFC] px-4 py-3`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <div className="flex items-baseline gap-2">
                    <span className={`font-mono-code text-[13px] font-extrabold ${d.color}`}>
                      {d.num}
                    </span>
                    <span className="font-hei-display text-[16px] font-extrabold text-[#0F172A]">
                      {d.title}
                    </span>
                  </div>
                  <span className={`font-mono-code text-[11.5px] font-bold ${d.color}`}>
                    {d.pillar}
                  </span>
                </div>
                <p className="mt-1.5 text-[12px] lg:text-[13px] leading-[1.55] text-[#334155]">
                  {d.summary}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-[#E2E8F0] pt-3 text-[12px] lg:text-[13px] text-[#475569]">
          <span className="text-[#0F172A] font-bold">
            谢谢各位老师、同学聆听 · 欢迎提问与指正
          </span>
          <div className="flex items-center gap-3.5">
            <span className="font-semibold text-[#64748B]">Q&A 备查：</span>
            {onJumpSlide ? (
              <>
                <button
                  type="button"
                  onClick={() => onJumpSlide(10)}
                  className="font-mono-code font-bold text-[#143A73] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A1 Infra
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(11)}
                  className="font-mono-code font-bold text-[#B45309] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A2 跨尺度与止损
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(12)}
                  className="font-mono-code font-bold text-[#143A73] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A3 全量台账
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(13)}
                  className="font-mono-code font-bold text-[#0D6E68] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A4 Roofline与日志
                </button>
              </>
            ) : (
              <span className="font-mono-code font-bold text-[#143A73]">
                A1 Infra · A2 跨尺度 · A3 全量台账 · A4 Roofline与日志
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A1 · SINGLE-GPU INFRA & REPRODUCIBILITY
  // =========================================================================
  if (slide.id === 'appendix_infra') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#143A73]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-3 grid grid-cols-12 gap-6 items-stretch">
          <div className="col-span-7 bg-white border border-[#CBD5E1] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="text-[12px] font-bold text-[#143A73] mb-2">
                RTX 4090 单卡工程底座 · 四个核心指标
              </div>
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-y-2 border-[#0F172A] text-[11.5px] text-[#0F172A]">
                    <th className="py-1.5 font-bold w-[22%]">工程模块</th>
                    <th className="py-1.5 font-bold w-[30%]">配置 / 约束</th>
                    <th className="py-1.5 font-bold w-[24%]">实测收益</th>
                    <th className="py-1.5 font-bold">拦截缺陷 / 机制</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0] text-[11.5px] lg:text-[12px] leading-[1.48]">
                  {INFRA_ROWS.map((r) => (
                    <tr key={r.module} className="align-top">
                      <td className="py-2.5 pr-2 font-bold text-[#0F172A]">{r.module}</td>
                      <td className="py-2.5 pr-2 font-mono-code text-[11px] text-[#334155] tabular-nums">
                        {r.spec}
                      </td>
                      <td className="py-2.5 pr-2 font-mono-code text-[11px] font-bold text-[#0D6E68] tabular-nums">
                        {r.impact}
                      </td>
                      <td className="py-2.5 text-[#334155]">{r.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pt-2 border-t border-[#E2E8F0] text-[11px] text-[#475569]">
              数据划分物理隔离：390 训 / 16 验 / 100 官方测；评测统一 BT.601 Y 通道不裁边 PSNR/SSIM + pyiqa（MUSIQ / MANIQA / DISTS / NIQE）。
            </div>
          </div>

          <div className="col-span-5 bg-[#F8FAFC] text-[#0F172A] border border-[#CBD5E1] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[12px] font-bold text-[#143A73] pb-2 border-b border-[#CBD5E1]">
                <span>单一真相源 · 可复现指令</span>
                <span className="font-mono-code text-[#475569]">commit fa57004</span>
              </div>
              <pre className="mt-3 font-mono-code text-[11px] lg:text-[11.5px] leading-[1.6] text-[#0F172A] whitespace-pre-wrap break-all">
{`# 1. 免训练物理诊断探针
python diffusion/oracle.py --scale 2

# 2. 构建 31.23 GB 零拷贝 memmap (21 s)
python exp/build_memmap.py --split train

# 3. 烧卡前全模型 tiling_gate 门禁
python exp/tiling_gate.py --all-models

# 4. WaveSR 正式主结果 (无投影+TTA: 34.41 dB)
python diffusion/eval_official.py \\
  --ckpt ckpts/wavesr_b64_haar8_muon.pt --tta 8

# 5. 探索性低频一致 (+WD-DCP: 34.46 dB)
python diffusion/eval_official.py \\
  --ckpt ckpts/wavesr_b64_haar8_muon.pt \\
  --wddcp-eta 0.12 --tta 8`}
              </pre>
            </div>
            <div className="pt-2 border-t border-[#CBD5E1] text-[11px] text-[#475569] leading-relaxed">
              全部 156 份实验原始记录固化于{' '}
              <span className="font-mono-code font-bold text-[#143A73]">docs/results/RESULT_LEDGER.md</span> 与{' '}
              <span className="font-mono-code font-bold text-[#143A73]">docs/INFRA.md</span>。
            </div>
          </div>
        </div>

        <SlideTakeawayRail takeaways={slide.keyTakeaways} accent={slide.accent} />
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A3 · FULL 12-MODEL STRATIFIED LEDGER & TEAM ATTRIBUTION
  // =========================================================================
  if (slide.id === 'appendix_ledger') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#143A73]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-2.5 bg-white border border-[#CBD5E1] px-4 py-2 flex flex-col justify-between overflow-hidden">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-y-2 border-[#0F172A] text-[11px] text-[#0F172A]">
                <th className="py-1 font-bold">模型（统一 A-strict 官方 100 对全图）</th>
                <th className="py-1 font-bold text-right">参数</th>
                <th className="py-1 font-bold text-right">预训练</th>
                <th className="py-1 font-bold text-right">真实样本</th>
                <th className="py-1 font-bold text-right">工时</th>
                <th className="py-1 font-bold text-right">PSNR (raw)</th>
                <th className="py-1 font-bold text-right">PSNR (+TTA)</th>
                <th className="py-1 font-bold text-right">SSIM-Y</th>
                <th className="py-1 font-bold text-right">MUSIQ</th>
                <th className="py-1 font-bold text-right">MANIQA</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-[11px] tabular-nums font-mono-code">
              {OFFICIAL_LADDER.map((row) => {
                const isPrimary = row.tier === 'primary';
                const isExp = row.tier === 'exploratory';
                const isUnet = row.tier === 'unet';
                const rowBg = isPrimary
                  ? 'bg-[#EFF6FF] font-bold text-[#0F172A]'
                  : isExp
                  ? 'bg-[#FFFBEB] text-[#0F172A]'
                  : isUnet
                  ? 'bg-[#F0FDFA] text-[#0F172A]'
                  : 'text-[#334155]';
                return (
                  <tr key={row.name} className={rowBg}>
                    <td className="py-1 font-sans">
                      <span
                        className={
                          isPrimary
                            ? 'text-[#143A73] font-extrabold'
                            : isExp
                            ? 'text-[#B45309] font-bold'
                            : isUnet
                            ? 'text-[#0D6E68] font-bold'
                            : 'font-semibold'
                        }
                      >
                        {row.name}
                      </span>
                      <span className="ml-2 text-[10px] text-[#64748B]">{row.tag}</span>
                    </td>
                    <td className="py-1 text-right">{row.params}</td>
                    <td className="py-1 text-right">{row.pretrain}</td>
                    <td className="py-1 text-right">{row.realSamples}</td>
                    <td className="py-1 text-right">{row.hours}</td>
                    <td className="py-1 text-right">{row.psnrRaw.toFixed(2)}</td>
                    <td className={`py-1 text-right ${isPrimary ? 'text-[#143A73] font-extrabold' : ''}`}>
                      {row.psnrTta !== null ? row.psnrTta.toFixed(2) : '—'}
                    </td>
                    <td className="py-1 text-right">{row.ssimY.toFixed(4)}</td>
                    <td className="py-1 text-right">{row.musiq.toFixed(2)}</td>
                    <td className="py-1 text-right">{row.maniqa.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="pt-1 text-[10px] text-[#475569]">
            * 含 3.2M BSRGAN 退化预训练（4.5h）+ 1.28M 真实微调（1.6h）；† 早停点实测；§ 推理低频一致投影扩展（η=0.12，高频增量 0.000000）；‡ 41.2M 跨预算参考；GT MANIQA = 0.3273。
          </div>
        </div>

        <div className="pt-2 border-t border-[#E2E8F0] grid grid-cols-4 gap-4 divide-x divide-[#E2E8F0]">
          {TEAM_MEMBERS.map((m, idx) => (
            <div key={m.name} className={idx > 0 ? 'pl-4' : ''}>
              <div className="flex items-baseline gap-2">
                <span className="font-hei-display text-[13px] font-extrabold text-[#0F172A]">
                  {m.name}
                </span>
                <span className="text-[11px] font-bold text-[#143A73] truncate">
                  {m.role}
                </span>
              </div>
              <p className="mt-0.5 text-[10.5px] leading-[1.4] text-[#475569] line-clamp-2">
                {m.detail}
              </p>
            </div>
          ))}
        </div>
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A4 · ROOFLINE + ZERO-INIT TRAINING CONVERGENCE LOG
  // =========================================================================
  if (slide.id === 'appendix_roofline_log') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#0D6E68]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-2.5 grid grid-cols-12 gap-4 items-stretch">
          <div className="col-span-7 bg-white border border-[#CBD5E1] p-2 flex items-center justify-center overflow-hidden">
            <ChartRenderer chartId="roofline_shape" className="w-full h-full max-h-full" />
          </div>

          <figure className="col-span-5 bg-white border border-[#CBD5E1] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig7_train_loss_curves.png"
                alt="阶段 A 零初始化残差头真实训练日志收敛曲线"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E2E8F0] text-[11px] leading-snug text-[#334155]">
              <strong className="text-[#143A73]">图 A-4 · 真实训练收敛日志（阶段 A）：</strong>
              无零初始化模型初期跌至 26.69 dB；零初始化残差头第 0 步稳站 31.73 dB 地板平滑升至 32.78 dB。
            </figcaption>
          </figure>
        </div>

        <SlideTakeawayRail takeaways={slide.keyTakeaways} accent={slide.accent} />
      </div>
    );
  }

  // =========================================================================
  // STANDARD CONTENT SLIDES (P02–P08 & A2)
  // =========================================================================
  return (
    <div
      key={slide.id}
      className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
    >
      <div className={`absolute inset-x-0 top-0 h-[3px] ${ACCENT_BAR[slide.accent]}`} />

      <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

      <div className="flex-1 min-h-0 my-2.5 bg-white border border-[#E2E8F0] px-2 py-1.5 flex items-center justify-center overflow-hidden">
        {slide.chartId && (
          <ChartRenderer chartId={slide.chartId} className="w-full h-full max-h-full" />
        )}
      </div>

      <SlideTakeawayRail takeaways={slide.keyTakeaways} accent={slide.accent} />
    </div>
  );
};

const SlideLightHeader: React.FC<{
  slide: SlideMeta;
  clockLabel: string;
  pageLabel: string;
}> = ({ slide, clockLabel, pageLabel }) => {
  const accentColor = ACCENT_TEXT[slide.accent];

  return (
    <header className="shrink-0">
      <div className="flex items-center justify-between text-[11.5px] lg:text-[12.5px] text-[#475569] pb-1.5 border-b border-[#E2E8F0]">
        <div className="flex items-center gap-2">
          <span className={`font-bold ${accentColor}`}>{slide.section}</span>
          <span className="text-[#CBD5E1]">·</span>
          <span className="truncate max-w-[680px] font-medium">{slide.subtitle}</span>
        </div>
        <div className="font-mono-code tabular-nums shrink-0 ml-3">
          <span>{clockLabel}</span>
          <span className="mx-2 text-[#CBD5E1]">|</span>
          <span className="font-bold text-[#0F172A]">{pageLabel}</span>
        </div>
      </div>

      <div className="mt-2 flex flex-col gap-0.5">
        <h2 className="font-hei-display text-[20px] lg:text-[24px] font-extrabold leading-snug tracking-tight text-[#0F172A]">
          {slide.title}
        </h2>
        <p className={`font-hei-display text-[13px] lg:text-[14.5px] font-bold leading-snug ${accentColor}`}>
          「{slide.quote}」
        </p>
      </div>
    </header>
  );
};

const SlideTakeawayRail: React.FC<{
  takeaways: string[];
  accent: SlideMeta['accent'];
}> = ({ takeaways, accent }) => {
  const colsClass = takeaways.length === 2 ? 'grid-cols-2' : 'grid-cols-3';
  const numColor = ACCENT_TEXT[accent];
  return (
    <footer
      className={`shrink-0 pt-2.5 border-t border-[#E2E8F0] grid ${colsClass} gap-5 divide-x divide-[#E2E8F0]`}
    >
      {takeaways.map((point, idx) => (
        <div key={idx} className={`flex items-start gap-2 ${idx > 0 ? 'pl-5' : ''}`}>
          <span className={`font-mono-code text-[11px] font-extrabold pt-0.5 shrink-0 tabular-nums ${numColor}`}>
            0{idx + 1}
          </span>
          <p className="text-[11.5px] lg:text-[12.5px] leading-[1.48] font-medium text-[#1E293B]">
            {point}
          </p>
        </div>
      ))}
    </footer>
  );
};
