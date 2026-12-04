import React, { useEffect, useMemo, useState } from 'react';
import { ArrowUpRight, Download, Pause, Play, RotateCcw } from 'lucide-react';
import { SLIDES, type SlideMeta } from '../data/slidesData';
import {
  buildPacingTimeline,
  computeMainDurationSec,
  formatClock,
} from '../lib/deck';

interface ScriptViewProps {
  onJumpToSlide: (index: number) => void;
}

const ACCENT_QUOTE_COLOR: Record<SlideMeta['accent'], string> = {
  navy: 'text-[#143A73]',
  teal: 'text-[#0D6E68]',
  crimson: 'text-[#C42B22]',
  amber: 'text-[#B45309]',
};

export const ScriptView: React.FC<ScriptViewProps> = ({ onJumpToSlide }) => {
  const timeline = useMemo(() => buildPacingTimeline(SLIDES), []);
  const totalSec = useMemo(() => computeMainDurationSec(SLIDES), []);

  const [elapsedSec, setElapsedSec] = useState(0);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      setElapsedSec((prev) => {
        if (prev + 1 >= totalSec) {
          setRunning(false);
          return totalSec;
        }
        return prev + 1;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [running, totalSec]);

  const activeMainIndex = useMemo(() => {
    if (elapsedSec <= 0) return 0;
    const found = timeline.findIndex(
      (entry) => !entry.isAppendix && elapsedSec >= entry.startSec && elapsedSec < entry.endSec
    );
    if (found >= 0) return found;
    return SLIDES.filter((s) => !s.isAppendix).length - 1;
  }, [elapsedSec, timeline]);

  const progressPct = totalSec > 0 ? Math.min(100, (elapsedSec / totalSec) * 100) : 0;

  return (
    <div className="max-w-[1040px] mx-auto px-6 py-10">
      {/* Header + Rehearsal Stopwatch Bar */}
      <header className="pb-6 border-b border-[#E2E8F0]">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div>
            <p className="text-[11.5px] tracking-[0.1em] uppercase text-[#143A73] font-bold">
              5-MINUTE REHEARSAL SCRIPT · EXACT 300s PACING
            </p>
            <h1 className="mt-1.5 font-hei-display text-[28px] font-extrabold text-[#0F172A]">
              五分钟凝练汇报讲稿与时间轴
            </h1>
            <p className="mt-1.5 text-[14px] text-[#475569]">
              10 页主报告严格卡点 05:00（15–40 秒/页，四大科学支柱层层推进），后附 4 页 Q&A 按需调用备查。
            </p>
          </div>
          <a
            href="/downloads/RealSR_汇报讲稿.md"
            download="RealSR_汇报讲稿.md"
            className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-[#143A73] hover:underline shrink-0 whitespace-nowrap"
          >
            <Download className="w-4 h-4" />
            下载 Markdown 讲稿
          </a>
        </div>

        {/* Minimal inline stopwatch rail */}
        <div className="mt-6 pt-5 border-t border-[#E2E8F0] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-baseline gap-4">
            <div className="font-mono-code tabular-nums text-[28px] font-bold text-[#0F172A] tracking-tight">
              {formatClock(elapsedSec)}
              <span className="text-[15px] text-[#64748B] font-normal">
                {' '}
                / {formatClock(totalSec)}
              </span>
            </div>
            <div className="text-[13px] text-[#475569]">
              当前节拍：
              <span className="font-bold text-[#143A73]">
                第 {SLIDES[activeMainIndex]?.code} 页 · {SLIDES[activeMainIndex]?.section}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => {
                if (elapsedSec >= totalSec) setElapsedSec(0);
                setRunning((r) => !r);
              }}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 bg-[#143A73] text-white text-[13px] font-semibold hover:bg-[#0E2C59] transition-colors cursor-pointer whitespace-nowrap"
            >
              {running ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {running ? '暂停计时' : elapsedSec > 0 && elapsedSec < totalSec ? '继续演练' : '开始 5 分钟演练'}
            </button>
            <button
              type="button"
              onClick={() => {
                setRunning(false);
                setElapsedSec(0);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-white border border-[#CBD5E1] text-[#334155] text-[13px] hover:border-[#0F172A] hover:text-[#0F172A] transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              归零
            </button>
          </div>
        </div>

        {/* Thin horizontal progress rule */}
        <div className="mt-3 h-[3px] w-full bg-[#E2E8F0] overflow-hidden">
          <div
            className="h-full bg-[#143A73] transition-[width] duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </header>

      {/* Main 13 slides + 3 appendix script timeline */}
      <div className="mt-8 divide-y divide-[#E2E8F0]">
        {SLIDES.map((slide, idx) => {
          const entry = timeline[idx];
          const isCurrent = !slide.isAppendix && running && idx === activeMainIndex;
          const isFirstAppendix = idx > 0 && slide.isAppendix && !SLIDES[idx - 1].isAppendix;

          return (
            <React.Fragment key={slide.id}>
              {isFirstAppendix && (
                <div className="pt-10 pb-3">
                  <p className="text-[11.5px] tracking-[0.1em] uppercase text-[#64748B] font-bold">
                    Q&A APPENDIX · 按需应答（不计入 5 分钟正文计时）
                  </p>
                </div>
              )}
              <article
                className={`py-6 grid grid-cols-12 gap-6 transition-colors ${
                  isCurrent ? 'bg-[#EFF6FF] -mx-4 px-4' : ''
                }`}
              >
                {/* Left 3 cols: Time & Slide Code */}
                <div className="col-span-12 sm:col-span-3 flex sm:flex-col justify-between sm:justify-start gap-1">
                  <div className="font-mono-code tabular-nums text-[13.5px] font-bold text-[#143A73]">
                    {slide.isAppendix ? `附录 ${slide.code}` : `P${slide.code}`}
                    {!slide.isAppendix && (
                      <span className="ml-2 text-[#64748B] font-normal">
                        {slide.durationSec}s
                      </span>
                    )}
                  </div>
                  <div className="font-mono-code tabular-nums text-[12px] text-[#64748B]">
                    {slide.isAppendix
                      ? 'Q&A 备查'
                      : `${formatClock(entry.startSec)} – ${formatClock(entry.endSec)}`}
                  </div>
                  <div className="text-[12px] text-[#475569] mt-1 hidden sm:block">
                    {slide.section}
                  </div>
                  {!slide.isAppendix && (
                    <button
                      type="button"
                      onClick={() => {
                        setElapsedSec(entry.startSec);
                      }}
                      className="mt-2 text-left text-[12px] text-[#64748B] hover:text-[#143A73] underline-offset-2 hover:underline cursor-pointer hidden sm:inline-block"
                    >
                      从此处计时
                    </button>
                  )}
                </div>

                {/* Right 9 cols: Title, Punchline, Spoken Script */}
                <div className="col-span-12 sm:col-span-9">
                  <div className="flex items-start justify-between gap-4">
                    <h2 className="font-hei-display text-[18px] font-extrabold text-[#0F172A] leading-snug">
                      {slide.title}
                    </h2>
                    <button
                      type="button"
                      onClick={() => onJumpToSlide(idx)}
                      className="inline-flex items-center gap-1 text-[12.5px] font-semibold text-[#143A73] hover:underline shrink-0 cursor-pointer whitespace-nowrap"
                    >
                      切到该页
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <p className={`mt-1.5 font-hei-display text-[14.5px] font-bold ${ACCENT_QUOTE_COLOR[slide.accent]}`}>
                    「{slide.quote}」
                  </p>

                  <p className="mt-3 text-[14.5px] leading-[1.85] text-[#1E293B]">
                    {slide.script}
                  </p>
                </div>
              </article>
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
};
