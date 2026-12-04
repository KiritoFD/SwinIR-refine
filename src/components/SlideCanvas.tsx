import React from 'react';
import {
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
    spec: 'RTX 4090 48 GB · 40 GB 预算',
    impact: 'U-Net 233 img/s · 34.7% MFU',
    note: '按模型实测峰值显存与张量核心 128 对齐宽度自动匹配批大小',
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
  // SLIDE 01 · COVER (Pure White High-Contrast Classroom Opening)
  // =========================================================================
  if (slide.id === 'cover') {
    const kpis = [
      {
        value: '34.46',
        unit: 'dB',
        label: 'WaveSR 主交付 PSNR-Y',
        sub: '+0.44 vs SwinIR · +2.73 vs Bicubic',
        color: 'text-[#143A73]',
      },
      {
        value: '34.7%',
        unit: 'MFU',
        label: '高 MFU 就是高效率（> DiT 30.8%）',
        sub: '交付 b64 单图算量 1/11 · 吞吐快 7.4×',
        color: 'text-[#0D6E68]',
      },
      {
        value: '87 / 100',
        unit: '',
        label: '逐图压倒 SwinIR-classical',
        sub: '无投影版 · Wilcoxon p = 1.31×10⁻¹⁴',
        color: 'text-[#143A73]',
      },
      {
        value: '1.6 h',
        unit: '',
        label: '单卡 4090 同预算重训工时',
        sub: '快 SRFormer/HAT 约 25× · 加载 3.1×',
        color: 'text-[#0D6E68]',
      },
    ];

    const findings = [
      {
        num: '01',
        tag: '高频真缺口',
        color: 'text-[#C42B22]',
        detail: '1/4–1/2 最高倍频程功率比 0.436，a* = 0.86',
      },
      {
        num: '02',
        tag: '亚像素斑块错位',
        color: 'text-[#143A73]',
        detail: '噪底 49 dB 非墙，0.3–0.4 px 错位定参考带',
      },
      {
        num: '03',
        tag: '局部二维重建',
        color: 'text-[#0D6E68]',
        detail: 'Attention is not all you need · Mamba Out!',
      },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-9 py-6 lg:px-12 lg:py-8"
      >
        {/* Top crisp accent hairline */}
        <div className="absolute inset-x-0 top-0 h-[4px] bg-[#143A73]" />

        {/* Header Strip */}
        <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3 text-[12px] lg:text-[13px] font-semibold text-[#475569]">
          <span className="text-[#143A73] tracking-[0.04em]">
            RealSR V3 ×2 · 真实图像超分辨率重建 · 5 分钟论文汇报
          </span>
          <span className="font-mono-code tabular-nums text-[#475569]">
            {clockLabel} · <strong className="text-[#0F172A]">{pageLabel}</strong>
          </span>
        </div>

        {/* Main 12-col Asymmetric Spread */}
        <div className="grid grid-cols-12 gap-8 lg:gap-10 items-center my-auto py-2">
          {/* Left 8 cols: Direct Concrete Problem Discovery Title + Punchline */}
          <div className="col-span-8 flex flex-col justify-center pr-2">
            <p className="text-[12px] lg:text-[13px] font-bold tracking-[0.08em] text-[#0D6E68] mb-2.5">
              问题诊断 · 架构推导 · 硬件算效 · 路线止损
            </p>
            <h1 className="font-hei-display text-[28px] lg:text-[36px] font-extrabold leading-[1.24] tracking-tight text-[#0F172A]">
              {slide.title}
            </h1>

            <div className="my-5 py-3.5 border-y border-[#CBD5E1] bg-[#F8FAFC] px-4">
              <p className="font-hei-display text-[17px] lg:text-[21px] font-bold leading-[1.4] text-[#143A73]">
                「{slide.quote}」
              </p>
            </div>

            <p className="text-[13.5px] lg:text-[15px] font-medium text-[#334155] leading-relaxed">
              {slide.subtitle}
            </p>

            {/* 3 Concrete Physical Findings */}
            <div className="mt-5 grid grid-cols-3 gap-4 pt-4 border-t border-[#E2E8F0]">
              {findings.map((f) => (
                <div key={f.num}>
                  <div className="flex items-baseline gap-1.5 mb-1">
                    <span className={`font-mono-code text-[12px] font-bold ${f.color}`}>{f.num}</span>
                    <span className={`text-[13px] lg:text-[14px] font-bold ${f.color}`}>{f.tag}</span>
                  </div>
                  <div className="text-[12px] lg:text-[12.5px] leading-[1.45] text-[#334155] font-medium">
                    {f.detail}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Right 4 cols: High-contrast Hairline KPI Rail */}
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
  // SLIDE 13 · CONCLUSION (Pure White Classroom Manifesto)
  // =========================================================================
  if (slide.id === 'conclusion') {
    const pillars = [
      {
        num: '01',
        tag: '空间与算效',
        color: 'text-[#143A73]',
        motto: 'Attention is not all you need · 高 MFU 就是高效率',
        summary:
          '超分靠局部卷积而非全图全局注意力。128 对齐 U-Net MFU 34.7% 反超 DiT 30.8%，交付 b64 单图算量仅 1/11、吞吐快 7.4×；Stride-1 保相位（+0.55 dB）胜过四倍扩参（+0.05 dB）。',
      },
      {
        num: '02',
        tag: '频域双向闭环',
        color: 'text-[#0D6E68]',
        motto: '空间交给 U-Net，频域交给 Haar',
        summary:
          '分频留在损失端绝不拆碎骨干（34.31 vs 双路 33.85）；训练补 2 级高频（剔除 LL）+ Muon（+0.15 dB），推理 WD-DCP 高频改写严格 0.000000 仅纠低频，登顶 34.46 dB。',
      },
      {
        num: '03',
        tag: '负面止损与边界',
        color: 'text-[#C42B22]',
        motto: 'Mamba Out!《三体Ⅱ》蚂蚁爬墓碑',
        summary:
          '1D 光栅割裂二维邻域且难走 Tensor Core（MFU ≥3.6%），4.7× 样本仍输 0.59M VDSR；流匹配与 GAN 均低于 Bicubic 地板。3.1× 零拷贝缓存与门禁支撑 156 份实验全部可复现。',
      },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-9 py-6 lg:px-12 lg:py-8"
      >
        <div className="absolute inset-x-0 top-0 h-[4px] bg-[#143A73]" />

        {/* Top bar */}
        <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3 text-[12px] lg:text-[13px] font-semibold text-[#475569]">
          <span className="text-[#143A73]">{slide.section}</span>
          <span className="font-mono-code tabular-nums">
            {clockLabel} · <strong className="text-[#0F172A]">{pageLabel}</strong>
          </span>
        </div>

        {/* Centerpiece Manifesto */}
        <div className="my-auto flex flex-col gap-5 lg:gap-6">
          <div>
            <h2 className="font-hei-display text-[26px] lg:text-[34px] font-extrabold leading-snug text-[#0F172A]">
              {slide.title}
            </h2>
            <div className="mt-3.5 py-3 px-4 border-y border-[#CBD5E1] bg-[#F8FAFC]">
              <p className="font-hei-display text-[17px] lg:text-[21px] font-bold text-[#143A73] leading-snug">
                「{slide.quote}」
              </p>
            </div>
          </div>

          {/* 3 Hairline-Divided Methodological Pillars */}
          <div className="grid grid-cols-3 gap-6 lg:gap-8 divide-x divide-[#E2E8F0]">
            {pillars.map((p, idx) => (
              <div key={p.num} className={idx > 0 ? 'pl-6 lg:pl-8' : ''}>
                <div className="flex items-baseline gap-2 mb-1.5">
                  <span className={`font-mono-code text-[13px] font-extrabold ${p.color}`}>
                    {p.num}
                  </span>
                  <span className="text-[12px] font-bold text-[#64748B]">
                    {p.tag}
                  </span>
                </div>
                <div className={`font-hei-display text-[15.5px] lg:text-[17.5px] font-extrabold mb-2 leading-snug ${p.color}`}>
                  {p.motto}
                </div>
                <p className="text-[12.5px] lg:text-[13.5px] leading-[1.62] text-[#334155]">
                  {p.summary}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom Q&A Bar */}
        <div className="flex items-center justify-between border-t border-[#E2E8F0] pt-3 text-[12px] lg:text-[13px] text-[#475569]">
          <span className="text-[#0F172A] font-bold">
            谢谢各位老师、同学聆听 · 欢迎批评指正
          </span>
          <div className="flex items-center gap-4">
            <span className="font-semibold text-[#64748B]">Q&A 备查附录：</span>
            {onJumpSlide ? (
              <>
                <button
                  type="button"
                  onClick={() => onJumpSlide(13)}
                  className="font-mono-code font-bold text-[#143A73] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A1 Infra 底座
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(14)}
                  className="font-mono-code font-bold text-[#0D6E68] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A2 实拍与收敛
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(15)}
                  className="font-mono-code font-bold text-[#143A73] hover:underline cursor-pointer whitespace-nowrap"
                >
                  A3 全量台账
                </button>
              </>
            ) : (
              <span className="font-mono-code font-bold text-[#143A73]">
                A1 Infra 底座 · A2 实拍与收敛 · A3 全量台账
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A1 · INFRA & REPRODUCIBILITY (Pure White Classroom Surface)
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
          {/* Left 7 cols: Booktabs Infra Table */}
          <div className="col-span-7 bg-white border border-[#CBD5E1] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="text-[12px] font-bold text-[#143A73] mb-2">
                RTX 4090 单卡工程底座 · 四个硬指标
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

          {/* Right 5 cols: Light Classroom Reproducibility Plate */}
          <div className="col-span-5 bg-[#F8FAFC] text-[#0F172A] border border-[#CBD5E1] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[12px] font-bold text-[#143A73] pb-2 border-b border-[#CBD5E1]">
                <span>单一真相源 · 可复现指令</span>
                <span className="font-mono-code text-[#475569]">commit fa57004</span>
              </div>
              <pre className="mt-3 font-mono-code text-[11px] lg:text-[11.5px] leading-[1.62] text-[#0F172A] whitespace-pre-wrap break-all">
{`# 1. 免训练三墙物理诊断
python diffusion/oracle.py --scale 2

# 2. 构建 31.23 GB 零拷贝 memmap (21 s)
python exp/build_memmap.py --split train

# 3. 烧卡前全模型 tiling_gate 边界门禁
python exp/tiling_gate.py --all-models

# 4. WaveSR 18.7M 主交付评测 (+WD-DCP+TTA)
python diffusion/eval_official.py \\
  --ckpt ckpts/wavesr_b64_haar8_muon.pt \\
  --wddcp-eta 0.12 --tta 8`}
              </pre>
            </div>
            <div className="pt-2.5 border-t border-[#CBD5E1] text-[11px] text-[#475569] leading-relaxed">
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
  // APPENDIX A2 · REAL PHOTOGRAPHIC & LOG VISUAL EVIDENCE
  // =========================================================================
  if (slide.id === 'appendix_visual') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#0D6E68]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-3 grid grid-cols-12 gap-5 items-stretch">
          <figure className="col-span-5 bg-white border border-[#CBD5E1] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig7_train_loss_curves.png"
                alt="真实训练日志收敛曲线：零初始化残差头消除冷启动崩塌"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E2E8F0] text-[11.5px] leading-snug text-[#334155]">
              <span className="font-bold text-[#143A73]">图 A-1 · 真实训练收敛日志</span>：无零初始化标准 SwinIR 初期崩至 26.69 dB；零初始化残差头稳站 31.73 dB 地板平滑升至 32.78 dB。
            </figcaption>
          </figure>

          <figure className="col-span-7 bg-white border border-[#CBD5E1] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig8_visual_comparison.png"
                alt="三组典型实拍 144×144 局部边缘放大对比"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E2E8F0] text-[11.5px] leading-snug text-[#334155]">
              <span className="font-bold text-[#0D6E68]">图 A-2 · 典型实拍 144×144 局部特写</span>：Canon_003 菜单文字（RGB +2.40 dB）、Canon_019 树梢松针（+2.24 dB）、Nikon_003 铁栅栏（+1.61 dB）显著抑锯齿与振铃。
            </figcaption>
          </figure>
        </div>

        <div className="pt-2 border-t border-[#E2E8F0] flex items-center justify-between text-[12px] text-[#475569]">
          <span>
            <strong className="text-[#0F172A]">诚实边界说明：</strong>
            上述两图基于阶段 A 本地留存原型检查点生成，用于定性佐证“零初始化机制”与“局部边缘视觉改善”，不替代正文主表中的 WaveSR 最终定量读数。
          </span>
        </div>
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A3 · FULL 12-MODEL LEDGER & TEAM ATTRIBUTION
  // =========================================================================
  if (slide.id === 'appendix_ledger') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <div className="absolute inset-x-0 top-0 h-[3px] bg-[#143A73]" />
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        {/* Full 12-row booktabs ledger */}
        <div className="flex-1 min-h-0 my-2.5 bg-white border border-[#CBD5E1] px-4 py-2 flex flex-col justify-between overflow-hidden">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-y-2 border-[#0F172A] text-[11px] text-[#0F172A]">
                <th className="py-1 font-bold">模型（统一 A-strict 官方 100 对全图）</th>
                <th className="py-1 font-bold text-right">参数</th>
                <th className="py-1 font-bold text-right">预训练</th>
                <th className="py-1 font-bold text-right">真实样本</th>
                <th className="py-1 font-bold text-right">工时</th>
                <th className="py-1 font-bold text-right">PSNR-Y (raw)</th>
                <th className="py-1 font-bold text-right">PSNR-Y (+TTA)</th>
                <th className="py-1 font-bold text-right">SSIM-Y</th>
                <th className="py-1 font-bold text-right">MUSIQ</th>
                <th className="py-1 font-bold text-right">MANIQA</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-[11px] tabular-nums font-mono-code">
              {OFFICIAL_LADDER.map((row) => {
                const isPrimary = row.name.includes('主交付');
                const isUnet = row.tier === 'unet';
                const rowBg = isPrimary
                  ? 'bg-[#EFF6FF] font-bold text-[#0F172A]'
                  : isUnet
                  ? 'bg-[#F0FDFA] text-[#0F172A]'
                  : 'text-[#334155]';
                return (
                  <tr key={row.name} className={rowBg}>
                    <td className="py-1 font-sans">
                      <span className={isPrimary ? 'text-[#143A73] font-bold' : isUnet ? 'text-[#0D6E68] font-bold' : 'font-semibold'}>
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
            * WaveSR 含 3.2M BSRGAN 退化预训练（4.5h）+ 1.28M 真实微调（1.6h，共 6.1h）；† SwinIR / HAT-L 为同墙钟/早停点实测；‡ WaveSR-L 为 41.2M 跨预算参考；GT MANIQA = 0.3273。
          </div>
        </div>

        {/* Team 4-col hairline strip */}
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
  // SLIDES 02–12 · PURE WHITE HIGH-LEGIBILITY CLASSROOM CONTENT SLIDE
  // =========================================================================
  return (
    <div
      key={slide.id}
      className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-white text-[#0F172A] border border-[#CBD5E1] shadow-[0_14px_40px_rgba(15,23,42,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
    >
      <div className={`absolute inset-x-0 top-0 h-[3px] ${ACCENT_BAR[slide.accent]}`} />

      <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

      {/* Dominant visual plate (~66% stage) */}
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
