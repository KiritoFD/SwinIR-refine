import React, { useEffect, useMemo, useState } from 'react';
import { ArrowUpRight, Download, Pause, Play, RotateCcw } from 'lucide-react';
import { SLIDES } from '../data/slidesData';
import {
  buildPacingTimeline,
  computeMainDurationSec,
  formatClock,
} from '../lib/deck';

interface ScriptViewProps {
  onJumpToSlide: (index: number) => void;
}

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
      <header className="pb-6 border-b border-[#E0DDD5]">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div>
            <p className="text-[11px] tracking-[0.14em] uppercase text-[#163A70] font-semibold">
              5-MINUTE REHEARSAL SCRIPT · EXACT 300s PACING
            </p>
            <h1 className="mt-1.5 font-serif-editorial text-[28px] font-bold text-[#14181F]">
              五分钟凝练汇报讲稿与时间轴
            </h1>
            <p className="mt-1.5 text-[14px] text-[#4B5563]">
              9 页主报告严格卡点 05:00（约 1,350 字，按 270 字/分钟自然语速），后附 3 页 Q&A 按需调用备查。
            </p>
          </div>
          <a
            href="/downloads/RealSR_汇报讲稿.md"
            download="RealSR_汇报讲稿.md"
            className="inline-flex items-center gap-1.5 text-[13px] font-medium text-[#163A70] hover:underline shrink-0"
          >
            <Download className="w-4 h-4" />
            下载 Markdown 讲稿
          </a>
        </div>

        {/* Minimal inline stopwatch rail */}
        <div className="mt-6 pt-5 border-t border-[#E0DDD5] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-baseline gap-4">
            <div className="font-mono-code tabular-nums text-[28px] font-semibold text-[#14181F] tracking-tight">
              {formatClock(elapsedSec)}
              <span className="text-[15px] text-[#656E7C] font-normal">
                {' '}
                / {formatClock(totalSec)}
              </span>
            </div>
            <div className="text-[12.5px] text-[#4B5563]">
              当前节拍：
              <span className="font-semibold text-[#163A70]">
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
              className="inline-flex items-center gap-1.5 px-4 py-1.5 bg-[#163A70] text-white text-[13px] font-medium hover:bg-[#102B54] transition-colors cursor-pointer"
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
              className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#CFCBC0] text-[#333C4A] text-[13px] hover:border-[#14181F] hover:text-[#14181F] transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              归零
            </button>
          </div>
        </div>

        {/* Thin horizontal progress rule */}
        <div className="mt-3 h-[3px] w-full bg-[#E5E2DA] overflow-hidden">
          <div
            className="h-full bg-[#163A70] transition-[width] duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </header>

      {/* Main 9 slides script timeline */}
      <div className="mt-8 divide-y divide-[#E0DDD5]">
        {SLIDES.map((slide, idx) => {
          const entry = timeline[idx];
          const isCurrent = !slide.isAppendix && running && idx === activeMainIndex;
          const isFirstAppendix = idx > 0 && slide.isAppendix && !SLIDES[idx - 1].isAppendix;

          return (
            <React.Fragment key={slide.id}>
              {isFirstAppendix && (
                <div className="pt-10 pb-3">
                  <p className="text-[11px] tracking-[0.14em] uppercase text-[#656E7C] font-semibold">
                    Q&A APPENDIX · 按需应答（不计入 5 分钟正文计时）
                  </p>
                </div>
              )}
              <article
                className={`py-6 grid grid-cols-12 gap-6 transition-colors ${
                  isCurrent ? 'bg-[#163A70]/[0.04] -mx-4 px-4' : ''
                }`}
              >
                {/* Left 3 cols: Time & Slide Code */}
                <div className="col-span-12 sm:col-span-3 flex sm:flex-col justify-between sm:justify-start gap-1">
                  <div className="font-mono-code tabular-nums text-[13px] font-semibold text-[#163A70]">
                    {slide.isAppendix ? `附录 ${slide.code}` : `P${slide.code}`}
                    {!slide.isAppendix && (
                      <span className="ml-2 text-[#656E7C] font-normal">
                        {slide.durationSec}s
                      </span>
                    )}
                  </div>
                  <div className="font-mono-code tabular-nums text-[12px] text-[#656E7C]">
                    {slide.isAppendix
                      ? 'Q&A 备查'
                      : `${formatClock(entry.startSec)} – ${formatClock(entry.endSec)}`}
                  </div>
                  <div className="text-[11.5px] text-[#656E7C] mt-1 hidden sm:block">
                    {slide.section}
                  </div>
                  {!slide.isAppendix && (
                    <button
                      type="button"
                      onClick={() => {
                        setElapsedSec(entry.startSec);
                      }}
                      className="mt-2 text-left text-[11.5px] text-[#656E7C] hover:text-[#163A70] underline-offset-2 hover:underline cursor-pointer hidden sm:inline-block"
                    >
                      从此处计时
                    </button>
                  )}
                </div>

                {/* Right 9 cols: Title, Punchline, Spoken Script */}
                <div className="col-span-12 sm:col-span-9">
                  <div className="flex items-start justify-between gap-4">
                    <h2 className="font-serif-editorial text-[18px] font-bold text-[#14181F] leading-snug">
                      {slide.title}
                    </h2>
                    <button
                      type="button"
                      onClick={() => onJumpToSlide(idx)}
                      className="inline-flex items-center gap-1 text-[12px] text-[#163A70] hover:underline shrink-0 cursor-pointer"
                    >
                      切到该页
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <p
                    className={`mt-1.5 font-serif-editorial text-[14px] font-medium ${
                      slide.id === 'mamba_out'
                        ? 'text-[#B83227]'
                        : slide.id === 'wavelet'
                        ? 'text-[#0F6B66]'
                        : 'text-[#163A70]'
                    }`}
                  >
                    「{slide.quote}」
                  </p>

                  <p className="mt-3 text-[14.5px] leading-[1.85] text-[#28303D]">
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
