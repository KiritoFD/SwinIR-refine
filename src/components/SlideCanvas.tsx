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

const QUOTE_ACCENT_BY_SLIDE: Record<string, string> = {
  diagnosis: 'text-[#163A70]',
  spatial: 'text-[#163A70]',
  hardware: 'text-[#163A70]',
  wavelet: 'text-[#0F6B66]',
  results: 'text-[#163A70]',
  mamba_out: 'text-[#B83227]',
  cross_scale: 'text-[#163A70]',
  appendix_infra: 'text-[#163A70]',
  appendix_visual: 'text-[#163A70]',
  appendix_ledger: 'text-[#163A70]',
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
  // SLIDE 01 · COVER (Dark Obsidian Editorial)
  // =========================================================================
  if (slide.id === 'cover') {
    const kpis = [
      { value: '34.46', unit: 'dB', label: 'WaveSR 主交付 PSNR-Y', sub: '+0.44 vs SwinIR · +2.73 vs Bicubic' },
      { value: '87 / 100', unit: '', label: '逐图胜 SwinIR-classical', sub: '无投影版 · p = 1.31×10⁻¹⁴' },
      { value: '7.4×', unit: '', label: '训练吞吐快于 DiT-S', sub: '1.6 h 单卡 · 快 SRFormer 约 25×' },
      { value: '3.1×', unit: '', label: '零拷贝 memmap 加载加速', sub: '31.23 GB · 156 份 A-strict 归档' },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#0D1520] text-[#F8F7F4] border border-[#1E2B3E] shadow-[0_18px_48px_rgba(13,21,32,0.22)] flex flex-col justify-between px-9 py-7 lg:px-12 lg:py-9"
      >
        {/* Subtle brass hairline top rule */}
        <div className="flex items-center justify-between border-b border-[#D4A24C]/30 pb-3 text-[11px] lg:text-[12px] tracking-[0.14em] uppercase text-[#D4A24C]">
          <span>RealSR V3 ×2 · 真实图像超分辨率重建 · 5 分钟论文汇报</span>
          <span className="font-mono-code tabular-nums text-[#9AA6B8]">
            {clockLabel} · {pageLabel}
          </span>
        </div>

        {/* Main 2-column asymmetric spread */}
        <div className="grid grid-cols-12 gap-8 lg:gap-10 items-center my-auto py-3">
          {/* Left 8 cols: Thesis & Punchline */}
          <div className="col-span-8 flex flex-col justify-center pr-2">
            <p className="text-[11px] lg:text-[12px] tracking-[0.18em] uppercase text-[#8E9DB2] mb-3">
              2D PHYSICAL INVERSE PROBLEM · INDUCTIVE BIAS REVISITED
            </p>
            <h1 className="font-serif-editorial text-[30px] lg:text-[40px] font-bold leading-[1.22] tracking-tight text-[#FAF8F3]">
              {slide.title}
            </h1>

            <div className="my-5 lg:my-6 py-3.5 border-y border-[#D4A24C]/35">
              <p className="font-serif-editorial text-[17px] lg:text-[21px] font-medium leading-[1.45] text-[#E6BC6E]">
                「{slide.quote}」
              </p>
            </div>

            <p className="text-[13px] lg:text-[15px] text-[#B8C4D4] leading-relaxed max-w-[92%]">
              {slide.subtitle}
            </p>

            <div className="mt-5 lg:mt-6 grid grid-cols-3 gap-4 pt-4 border-t border-white/10 text-[11px] lg:text-[12px] text-[#9AA6B8]">
              <div>
                <div className="text-[#D4A24C] font-medium mb-0.5">空间偏置</div>
                <div className="text-[#DCE3EC]">Attention is not all you need</div>
              </div>
              <div>
                <div className="text-[#56B8B1] font-medium mb-0.5">频域闭环</div>
                <div className="text-[#DCE3EC]">空间归 U-Net，频域归 Haar</div>
              </div>
              <div>
                <div className="text-[#E06D64] font-medium mb-0.5">负面止损</div>
                <div className="text-[#DCE3EC]">Mamba Out! 蚂蚁爬墓碑</div>
              </div>
            </div>
          </div>

          {/* Right 4 cols: Unboxed hairline-divided KPI rail */}
          <div className="col-span-4 border-l border-[#D4A24C]/25 pl-7 lg:pl-8 flex flex-col justify-center divide-y divide-white/10">
            {kpis.map((kpi) => (
              <div key={kpi.label} className="py-3 first:pt-0 last:pb-0">
                <div className="flex items-baseline gap-1.5">
                  <span className="font-mono-code tabular-nums text-[24px] lg:text-[30px] font-semibold tracking-tight text-[#FAF8F3]">
                    {kpi.value}
                  </span>
                  {kpi.unit && (
                    <span className="font-mono-code text-[12px] lg:text-[13px] text-[#D4A24C]">
                      {kpi.unit}
                    </span>
                  )}
                </div>
                <div className="text-[11.5px] lg:text-[12.5px] font-medium text-[#D6DFEA] mt-0.5">
                  {kpi.label}
                </div>
                <div className="font-mono-code text-[10px] lg:text-[10.5px] text-[#8E9DB2] mt-0.5 tabular-nums">
                  {kpi.sub}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom attribution strip */}
        <div className="flex items-center justify-between border-t border-white/12 pt-3 text-[11px] lg:text-[12px] text-[#8E9DB2]">
          <span>汇报团队：肖阳 · 谢志得 · 曲泽阳 · 房天乐</span>
          <span className="font-mono-code tabular-nums">
            RTX 4090 48 GB · RealSR V3 (390 / 16 / 100) · Commit fa57004
          </span>
        </div>
      </div>
    );
  }

  // =========================================================================
  // SLIDE 09 · CONCLUSION (Dark Obsidian Manifesto)
  // =========================================================================
  if (slide.id === 'conclusion') {
    const pillars = [
      {
        num: '01',
        tag: '空间维度',
        accent: 'text-[#D4A24C]',
        motto: 'Attention is not all you need',
        summary: 'Stride-1 浅层 3×3 卷积守亚像素相位（+0.55 dB 胜 4× 扩参 +0.05 dB），32²/16² 再启自注意力，1:2:4:4 均衡金字塔。',
      },
      {
        num: '02',
        tag: '频域维度',
        accent: 'text-[#56B8B1]',
        motto: '空间归 U-Net，频域归 Haar',
        summary: '分频留在损失端绝不拆网（胜双路 +0.46 dB）；训练补高频 + Muon（+0.15 dB），推理 WD-DCP 高频零改写只纠低频。',
      },
      {
        num: '03',
        tag: '算效与证伪',
        accent: 'text-[#E06D64]',
        motto: 'Mamba Out! 蚂蚁爬墓碑',
        summary: '1D 扫描割裂二维近邻且难走 Tensor Core（MFU ≥3.6%）；4.7× 样本仍输 0.59M VDSR。单卡效率看真实吞吐（7.4× / 25×）。',
      },
    ];

    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#0D1520] text-[#F8F7F4] border border-[#1E2B3E] shadow-[0_18px_48px_rgba(13,21,32,0.22)] flex flex-col justify-between px-9 py-7 lg:px-12 lg:py-9"
      >
        {/* Top bar */}
        <div className="flex items-center justify-between border-b border-[#D4A24C]/30 pb-3 text-[11px] lg:text-[12px] tracking-[0.12em] uppercase text-[#D4A24C]">
          <span>{slide.section}</span>
          <span className="font-mono-code tabular-nums text-[#9AA6B8]">
            {clockLabel} · {pageLabel}
          </span>
        </div>

        {/* Centerpiece thesis & Bitter Lesson punchline */}
        <div className="my-auto flex flex-col gap-6 lg:gap-7">
          <div>
            <h2 className="font-serif-editorial text-[26px] lg:text-[34px] font-bold leading-snug text-[#FAF8F3]">
              {slide.title}
            </h2>
            <div className="mt-4 py-3.5 border-y border-[#D4A24C]/35">
              <p className="font-serif-editorial text-[18px] lg:text-[23px] font-medium text-[#E6BC6E] leading-snug">
                「{slide.quote}」
              </p>
            </div>
          </div>

          {/* 3 hairline-divided pillars */}
          <div className="grid grid-cols-3 gap-6 lg:gap-8 divide-x divide-white/12">
            {pillars.map((p, idx) => (
              <div key={p.num} className={idx > 0 ? 'pl-6 lg:pl-8' : ''}>
                <div className="flex items-baseline gap-2.5 mb-2">
                  <span className={`font-mono-code text-[12px] font-semibold ${p.accent}`}>
                    {p.num}
                  </span>
                  <span className="text-[11px] tracking-[0.14em] uppercase text-[#8E9DB2]">
                    {p.tag}
                  </span>
                </div>
                <div className="font-serif-editorial text-[16px] lg:text-[19px] font-semibold text-[#FAF8F3] mb-2 leading-snug">
                  {p.motto}
                </div>
                <p className="text-[12px] lg:text-[13px] leading-[1.6] text-[#B8C4D4]">
                  {p.summary}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom Q&A bar */}
        <div className="flex items-center justify-between border-t border-white/12 pt-3 text-[11px] lg:text-[12px] text-[#9AA6B8]">
          <span className="text-[#FAF8F3] font-medium">
            谢谢各位老师、同学聆听 · 欢迎批评指正
          </span>
          <div className="flex items-center gap-4">
            <span>Q&A 备查附录：</span>
            {onJumpSlide ? (
              <>
                <button
                  type="button"
                  onClick={() => onJumpSlide(9)}
                  className="font-mono-code text-[#D4A24C] hover:underline cursor-pointer"
                >
                  A1 Infra 底座
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(10)}
                  className="font-mono-code text-[#D4A24C] hover:underline cursor-pointer"
                >
                  A2 实拍与收敛
                </button>
                <button
                  type="button"
                  onClick={() => onJumpSlide(11)}
                  className="font-mono-code text-[#D4A24C] hover:underline cursor-pointer"
                >
                  A3 全量台账
                </button>
              </>
            ) : (
              <span className="font-mono-code text-[#D4A24C]">
                A1 Infra 底座 · A2 实拍与收敛 · A3 全量台账
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  // =========================================================================
  // APPENDIX A1 · INFRA & REPRODUCIBILITY
  // =========================================================================
  if (slide.id === 'appendix_infra') {
    return (
      <div
        key={slide.id}
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#F8F7F4] text-[#14181F] border border-[#E0DDD5] shadow-[0_12px_36px_rgba(20,24,31,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-3 grid grid-cols-12 gap-6 items-stretch">
          {/* Left 7 cols: Booktabs Infra Table */}
          <div className="col-span-7 bg-white border border-[#E0DDD5] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="text-[11px] tracking-[0.12em] uppercase text-[#656E7C] mb-2 font-medium">
                RTX 4090 单卡工程底座 · 四个硬指标
              </div>
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-y border-[#14181F] text-[11px] text-[#333C4A]">
                    <th className="py-1.5 font-semibold w-[22%]">工程模块</th>
                    <th className="py-1.5 font-semibold w-[30%]">配置 / 约束</th>
                    <th className="py-1.5 font-semibold w-[24%]">实测收益</th>
                    <th className="py-1.5 font-semibold">拦截缺陷 / 机制</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E0DDD5] text-[11px] lg:text-[11.5px] leading-[1.45]">
                  {INFRA_ROWS.map((r) => (
                    <tr key={r.module} className="align-top">
                      <td className="py-2.5 pr-2 font-semibold text-[#14181F]">{r.module}</td>
                      <td className="py-2.5 pr-2 font-mono-code text-[10.5px] text-[#333C4A] tabular-nums">
                        {r.spec}
                      </td>
                      <td className="py-2.5 pr-2 font-mono-code text-[10.5px] font-semibold text-[#163A70] tabular-nums">
                        {r.impact}
                      </td>
                      <td className="py-2.5 text-[#333C4A]">{r.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pt-2 border-t border-[#E0DDD5] text-[10.5px] text-[#656E7C]">
              数据划分物理隔离：390 训 / 16 验 / 100 官方测；评测统一 BT.601 Y 通道不裁边 PSNR/SSIM + pyiqa（MUSIQ / MANIQA / DISTS / NIQE）。
            </div>
          </div>

          {/* Right 5 cols: Reproducibility command plate */}
          <div className="col-span-5 bg-[#0D1520] text-[#E6ECF5] border border-[#1E2B3E] px-5 py-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between text-[10.5px] tracking-[0.12em] uppercase text-[#D4A24C] pb-2 border-b border-white/12">
                <span>单一真相源 · 可复现指令</span>
                <span className="font-mono-code text-[#8E9DB2]">commit fa57004</span>
              </div>
              <pre className="mt-3 font-mono-code text-[10px] lg:text-[10.5px] leading-[1.6] text-[#DCE4F0] whitespace-pre-wrap break-all">
{`# 1. 免训练三墙物理诊断
python exp/oracle.py --scale 2

# 2. 构建 31.23 GB 零拷贝 memmap (21 s)
python exp/build_memmap.py --split train

# 3. 烧卡前全模型 tiling_gate 边界门禁
python exp/tiling_gate.py --all-models

# 4. WaveSR 18.7M 主交付评测 (+WD-DCP+TTA)
python exp/eval_strict.py \\
  --ckpt ckpts/wavesr_b64_haar8_muon.pt \\
  --wddcp-eta 0.12 --tta 8`}
              </pre>
            </div>
            <div className="pt-2.5 border-t border-white/12 text-[10.5px] text-[#9AA6B8] leading-relaxed">
              所有 156 份实验原始记录固化于 <span className="font-mono-code text-[#E6BC6E]">docs/results/RESULT_LEDGER.md</span> 与 <span className="font-mono-code text-[#E6BC6E]">docs/INFRA.md</span>，杜绝跨协议混比。
            </div>
          </div>
        </div>

        <SlideTakeawayRail takeaways={slide.keyTakeaways} />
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
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#F8F7F4] text-[#14181F] border border-[#E0DDD5] shadow-[0_12px_36px_rgba(20,24,31,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        <div className="flex-1 min-h-0 my-3 grid grid-cols-12 gap-5 items-stretch">
          <figure className="col-span-5 bg-white border border-[#E0DDD5] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig7_train_loss_curves.png"
                alt="真实训练日志收敛曲线：零初始化残差头消除冷启动崩塌"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E0DDD5] text-[10.5px] leading-snug text-[#333C4A]">
              <span className="font-semibold text-[#163A70]">图 A-1 · 真实训练收敛日志</span>：无零初始化标准 SwinIR 初期崩至 26.69 dB；零初始化残差头稳站 31.73 dB 地板平滑升至 32.78 dB。
            </figcaption>
          </figure>

          <figure className="col-span-7 bg-white border border-[#E0DDD5] p-3 flex flex-col min-h-0">
            <div className="flex-1 min-h-0 flex items-center justify-center overflow-hidden">
              <img
                src="/figs/fig8_visual_comparison.png"
                alt="三组典型实拍 144×144 局部边缘放大对比"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <figcaption className="mt-2 pt-2 border-t border-[#E0DDD5] text-[10.5px] leading-snug text-[#333C4A]">
              <span className="font-semibold text-[#0F6B66]">图 A-2 · 典型实拍 144×144 局部特写</span>：Canon_003 菜单文字（RGB +2.40 dB）、Canon_019 树梢松针（+2.24 dB）、Nikon_003 铁栅栏（+1.61 dB）显著抑锯齿与振铃。
            </figcaption>
          </figure>
        </div>

        <div className="pt-2 border-t border-[#E0DDD5] flex items-center justify-between text-[11px] text-[#656E7C]">
          <span>
            <strong className="text-[#14181F]">诚实边界说明：</strong>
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
        className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#F8F7F4] text-[#14181F] border border-[#E0DDD5] shadow-[0_12px_36px_rgba(20,24,31,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
      >
        <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

        {/* Full 12-row booktabs ledger */}
        <div className="flex-1 min-h-0 my-2.5 bg-white border border-[#E0DDD5] px-4 py-2.5 flex flex-col justify-between overflow-hidden">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-y border-[#14181F] text-[10.5px] text-[#333C4A]">
                <th className="py-1 font-semibold">模型（统一 A-strict 官方 100 对全图）</th>
                <th className="py-1 font-semibold text-right">参数</th>
                <th className="py-1 font-semibold text-right">预训练</th>
                <th className="py-1 font-semibold text-right">真实样本</th>
                <th className="py-1 font-semibold text-right">工时</th>
                <th className="py-1 font-semibold text-right">PSNR-Y (raw)</th>
                <th className="py-1 font-semibold text-right">PSNR-Y (+TTA)</th>
                <th className="py-1 font-semibold text-right">SSIM-Y</th>
                <th className="py-1 font-semibold text-right">MUSIQ</th>
                <th className="py-1 font-semibold text-right">MANIQA</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECEAE4] text-[10.5px] tabular-nums font-mono-code">
              {OFFICIAL_LADDER.map((row) => {
                const isPrimary = row.name.includes('主交付');
                const isUnet = row.tier === 'unet';
                const rowBg = isPrimary
                  ? 'bg-[#163A70]/[0.07] font-semibold text-[#14181F]'
                  : isUnet
                  ? 'bg-[#0F6B66]/[0.06] text-[#14181F]'
                  : 'text-[#333C4A]';
                return (
                  <tr key={row.name} className={rowBg}>
                    <td className="py-1 font-sans">
                      <span className={isPrimary ? 'text-[#163A70] font-semibold' : ''}>
                        {row.name}
                      </span>
                      <span className="ml-2 text-[9.5px] text-[#656E7C]">{row.tag}</span>
                    </td>
                    <td className="py-1 text-right">{row.params}</td>
                    <td className="py-1 text-right">{row.pretrain}</td>
                    <td className="py-1 text-right">{row.realSamples}</td>
                    <td className="py-1 text-right">{row.hours}</td>
                    <td className="py-1 text-right">{row.psnrRaw.toFixed(2)}</td>
                    <td className={`py-1 text-right ${isPrimary ? 'text-[#163A70] font-bold' : ''}`}>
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
          <div className="pt-1 text-[9.5px] text-[#656E7C]">
            * WaveSR 含 3.2M BSRGAN 退化预训练（4.5h）+ 1.28M 真实微调（1.6h，共 6.1h）；† SwinIR / HAT-L 为同墙钟/早停点实测；‡ WaveSR-L 为 41.2M 跨预算参考；GT MANIQA = 0.3273。
          </div>
        </div>

        {/* Team 4-col hairline strip */}
        <div className="pt-2 border-t border-[#E0DDD5] grid grid-cols-4 gap-4 divide-x divide-[#E0DDD5]/80">
          {TEAM_MEMBERS.map((m, idx) => (
            <div key={m.name} className={idx > 0 ? 'pl-4' : ''}>
              <div className="flex items-baseline gap-2">
                <span className="font-serif-editorial text-[12px] font-bold text-[#14181F]">
                  {m.name}
                </span>
                <span className="text-[10px] font-medium text-[#163A70] truncate">
                  {m.role}
                </span>
              </div>
              <p className="mt-0.5 text-[9.5px] leading-[1.38] text-[#656E7C] line-clamp-2">
                {m.detail}
              </p>
            </div>
          ))}
        </div>
      </div>
    );
  }

  // =========================================================================
  // SLIDES 02–08 · STANDARD LIGHT ARCHIVAL EDITORIAL SLIDE
  // =========================================================================
  return (
    <div
      key={slide.id}
      className="animate-slide-reveal relative aspect-[16/9] w-full overflow-hidden bg-[#F8F7F4] text-[#14181F] border border-[#E0DDD5] shadow-[0_12px_36px_rgba(20,24,31,0.08)] flex flex-col justify-between px-7 py-5 lg:px-9 lg:py-6"
    >
      <SlideLightHeader slide={slide} clockLabel={clockLabel} pageLabel={pageLabel} />

      {/* Dominant visual plate (~64% stage) */}
      <div className="flex-1 min-h-0 my-3 bg-white border border-[#E0DDD5] px-3 py-2 flex items-center justify-center overflow-hidden">
        {slide.chartId && (
          <ChartRenderer chartId={slide.chartId} className="w-full h-full max-h-full" />
        )}
      </div>

      <SlideTakeawayRail takeaways={slide.keyTakeaways} />
    </div>
  );
};

const SlideLightHeader: React.FC<{
  slide: SlideMeta;
  clockLabel: string;
  pageLabel: string;
}> = ({ slide, clockLabel, pageLabel }) => {
  const quoteAccent = QUOTE_ACCENT_BY_SLIDE[slide.id] ?? 'text-[#163A70]';

  return (
    <header className="shrink-0">
      <div className="flex items-center justify-between text-[10.5px] lg:text-[11.5px] text-[#656E7C] pb-1.5 border-b border-[#E0DDD5]">
        <div className="flex items-center gap-2 tracking-[0.06em]">
          <span className="font-semibold text-[#163A70]">{slide.section}</span>
          <span className="text-[#C6C0B4]">·</span>
          <span className="truncate max-w-[640px]">{slide.subtitle}</span>
        </div>
        <div className="font-mono-code tabular-nums shrink-0 ml-3">
          <span>{clockLabel}</span>
          <span className="mx-2 text-[#C6C0B4]">|</span>
          <span className="font-semibold text-[#14181F]">{pageLabel}</span>
        </div>
      </div>

      <div className="mt-2 flex flex-col gap-0.5">
        <h2 className="font-serif-editorial text-[20px] lg:text-[24px] font-bold leading-snug tracking-tight text-[#14181F]">
          {slide.title}
        </h2>
        <p className={`font-serif-editorial text-[12.5px] lg:text-[14px] font-medium leading-snug ${quoteAccent}`}>
          「{slide.quote}」
        </p>
      </div>
    </header>
  );
};

const SlideTakeawayRail: React.FC<{ takeaways: string[] }> = ({ takeaways }) => {
  const colsClass = takeaways.length === 2 ? 'grid-cols-2' : 'grid-cols-3';
  return (
    <footer
      className={`shrink-0 pt-2.5 border-t border-[#E0DDD5] grid ${colsClass} gap-5 divide-x divide-[#E0DDD5]/80`}
    >
      {takeaways.map((point, idx) => (
        <div key={idx} className={`flex items-start gap-2 ${idx > 0 ? 'pl-5' : ''}`}>
          <span className="font-mono-code text-[10px] font-semibold text-[#8A6B2F] pt-0.5 shrink-0 tabular-nums">
            0{idx + 1}
          </span>
          <p className="text-[10.5px] lg:text-[11.5px] leading-[1.48] text-[#333C4A]">
            {point}
          </p>
        </div>
      ))}
    </footer>
  );
};
