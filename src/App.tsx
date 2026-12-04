import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  FileText,
  Grid,
  Maximize2,
  Minimize2,
  X,
} from 'lucide-react';
import { SLIDES, type ChartId } from './data/slidesData';
import {
  buildPacingTimeline,
  clampSlideIndex,
  computeMainDurationSec,
  formatClock,
} from './lib/deck';
import { SlideCanvas } from './components/SlideCanvas';
import { ChartGalleryView } from './components/ChartGalleryView';
import { ScriptView } from './components/ScriptView';
import { ReportView } from './components/ReportView';
import { ChartRenderer } from './components/charts';

type ViewMode = 'deck' | 'charts' | 'script' | 'report';

const VALID_EXPORT_CHARTS = new Set<ChartId>([
  'diagnosis_probes',
  'attention_receptive_field',
  'hardware_alignment',
  'inductive_bias_scaling',
  'space_freq_wavelet',
  'mamba_out',
  'ladder_and_ablation',
  'negative_ledger',
  'cross_scale',
  'roofline_shape',
]);

const ACCENT_LABEL_COLOR: Record<string, string> = {
  navy: 'text-[#143A73]',
  teal: 'text-[#0D6E68]',
  crimson: 'text-[#C42B22]',
  amber: 'text-[#B45309]',
};

export function App() {
  // Dedicated full-bleed chart export route for crisp PPTX PNG capture
  const exportChart = useMemo(() => {
    const param = new URLSearchParams(window.location.search).get('exportChart');
    if (param && VALID_EXPORT_CHARTS.has(param as ChartId)) {
      return param as ChartId;
    }
    return null;
  }, []);

  const [view, setView] = useState<ViewMode>('deck');
  const [slideIdx, setSlideIdx] = useState(0);
  const [showNotes, setShowNotes] = useState(false);
  const [showOverview, setShowOverview] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  const timeline = useMemo(() => buildPacingTimeline(SLIDES), []);
  const mainSlides = useMemo(() => SLIDES.filter((s) => !s.isAppendix), []);
  const totalMainDuration = useMemo(() => computeMainDurationSec(SLIDES), []);

  const currentSlide = SLIDES[slideIdx];
  const currentTiming = timeline[slideIdx];

  const goTo = useCallback((idx: number) => {
    setSlideIdx(clampSlideIndex(idx, SLIDES.length));
  }, []);

  const goPrev = useCallback(() => {
    setSlideIdx((i) => clampSlideIndex(i - 1, SLIDES.length));
  }, []);

  const goNext = useCallback(() => {
    setSlideIdx((i) => clampSlideIndex(i + 1, SLIDES.length));
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) {
      stageRef.current?.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useEffect(() => {
    if (exportChart) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;

      if (e.key === 'Escape') {
        if (showOverview) setShowOverview(false);
        return;
      }

      if (view !== 'deck') return;

      if (e.key === 'ArrowRight' || e.key === 'PageDown' || (e.key === ' ' && !showOverview)) {
        e.preventDefault();
        goNext();
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        goPrev();
      } else if (e.key === 'n' || e.key === 'N') {
        setShowNotes((v) => !v);
      } else if (e.key === 'g' || e.key === 'G') {
        setShowOverview((v) => !v);
      } else if (e.key === 'f' || e.key === 'F') {
        toggleFullscreen();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [exportChart, view, showOverview, goNext, goPrev, toggleFullscreen]);

  const jumpToSlideFromSecondary = useCallback((idx: number) => {
    setSlideIdx(clampSlideIndex(idx, SLIDES.length));
    setView('deck');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  // Pure chart export mode (1680x630 exact 8:3 aspect matching 1120x420 viewBox for crisp PPTX PNG capture)
  if (exportChart) {
    return (
      <div
        id="export-chart-stage"
        className="w-[1680px] h-[630px] bg-white flex items-center justify-center overflow-hidden"
      >
        <ChartRenderer chartId={exportChart} className="w-full h-full" />
      </div>
    );
  }

  const navItems: Array<{ id: ViewMode; label: string }> = [
    { id: 'deck', label: '演示文稿' },
    { id: 'charts', label: '精修图表' },
    { id: 'script', label: '五分钟讲稿' },
    { id: 'report', label: '实验报告' },
  ];

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      {/* Strict 3-Zone Classroom Top Bar */}
      <header className="sticky top-0 z-30 h-14 bg-white border-b border-[#E2E8F0]">
        <div className="max-w-[1320px] h-full mx-auto px-6 flex items-center justify-between gap-6">
          {/* Zone 1: Brand wordmark */}
          <button
            type="button"
            onClick={() => setView('deck')}
            className="flex items-baseline gap-2.5 whitespace-nowrap shrink-0 cursor-pointer text-left"
          >
            <span className="font-hei-display text-[17px] font-extrabold tracking-tight text-[#143A73]">
              WaveSR
            </span>
            <span className="text-[12px] font-mono-code font-medium text-[#64748B]">
              RealSR V3 ×2 · 10 页 / 5 min
            </span>
          </button>

          {/* Zone 2: Clean 4-item text navigation */}
          <nav className="flex items-center gap-8" aria-label="主导航">
            {navItems.map((item) => {
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setView(item.id)}
                  className={`relative h-14 flex items-center text-[13.5px] whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    active
                      ? 'text-[#143A73] font-bold'
                      : 'text-[#475569] hover:text-[#0F172A] font-medium'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute inset-x-0 bottom-0 h-[2.5px] bg-[#143A73]" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single primary CTA */}
          <a
            href="/downloads/RealSR_真实超分_论文汇报.pptx"
            download="RealSR_真实超分_论文汇报.pptx"
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 bg-[#143A73] text-white text-[12.5px] font-semibold hover:bg-[#0E2C59] transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            下载 PPTX
          </a>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex flex-col">
        {view === 'deck' && (
          <div
            ref={stageRef}
            className={`flex-1 flex flex-col justify-between ${
              isFullscreen ? 'bg-white px-6 py-4' : 'max-w-[1260px] w-full mx-auto px-5 py-4'
            }`}
          >
            {/* Stage wrapper */}
            <div className="flex-1 flex items-center justify-center relative">
              <SlideCanvas
                slide={currentSlide}
                timing={currentTiming}
                totalMain={mainSlides.length}
                onJumpSlide={goTo}
              />
            </div>

            {/* Minimal Bottom Control Bar */}
            <div className="mt-3.5 pt-3 border-t border-[#E2E8F0] text-[#334155] flex flex-wrap items-center justify-between gap-4">
              {/* Left: Prev / Index / Next */}
              <div className="flex items-center gap-3 shrink-0">
                <button
                  type="button"
                  onClick={goPrev}
                  disabled={slideIdx === 0}
                  aria-label="上一页"
                  className="p-1.5 bg-white border border-[#CBD5E1] hover:border-[#143A73] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="font-mono-code tabular-nums text-[13px] font-semibold min-w-[92px] text-center text-[#0F172A]">
                  {currentSlide.isAppendix ? (
                    <span>附录 {currentSlide.code}</span>
                  ) : (
                    <span>
                      {currentSlide.code} / {String(mainSlides.length).padStart(2, '0')}
                    </span>
                  )}
                </span>
                <button
                  type="button"
                  onClick={goNext}
                  disabled={slideIdx === SLIDES.length - 1}
                  aria-label="下一页"
                  className="p-1.5 bg-white border border-[#CBD5E1] hover:border-[#143A73] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>

              {/* Center: Interactive 5-minute Pacing Rail (13 main + 3 appendix) */}
              <div className="flex-1 min-w-[260px] max-w-[660px] flex flex-col gap-1">
                <div className="flex items-center gap-1 h-2.5">
                  {SLIDES.map((s, idx) => {
                    const isActive = idx === slideIdx;
                    const isPast = !s.isAppendix && !currentSlide.isAppendix && idx < slideIdx;
                    const flexGrow = s.isAppendix ? 15 : s.durationSec;
                    return (
                      <React.Fragment key={s.id}>
                        {idx === mainSlides.length && (
                          <span
                            className="w-[1.5px] h-3.5 bg-[#94A3B8] mx-1 shrink-0"
                            aria-hidden="true"
                          />
                        )}
                        <button
                          type="button"
                          onClick={() => goTo(idx)}
                          title={`${s.isAppendix ? `附录 ${s.code}` : `P${s.code}`} · ${s.title}${
                            s.durationSec ? ` (${s.durationSec}s)` : ' (Q&A)'
                          }`}
                          style={{ flexGrow }}
                          className={`h-full transition-colors cursor-pointer ${
                            isActive
                              ? s.isAppendix
                                ? 'bg-[#0D6E68]'
                                : 'bg-[#143A73]'
                              : isPast
                              ? 'bg-[#143A73]/45 hover:bg-[#143A73]/70'
                              : s.isAppendix
                              ? 'bg-[#CBD5E1] hover:bg-[#94A3B8]'
                              : 'bg-[#E2E8F0] hover:bg-[#94A3B8]'
                          }`}
                        />
                      </React.Fragment>
                    );
                  })}
                </div>
                <div className="flex items-center justify-between text-[11.5px] font-mono-code tabular-nums text-[#64748B]">
                  <span className="truncate max-w-[380px] font-sans font-medium text-[#475569]">
                    {currentSlide.section}
                  </span>
                  <span>
                    {currentSlide.isAppendix
                      ? 'Q&A 备查页（不计入 05:00）'
                      : `${formatClock(currentTiming.endSec)} / ${formatClock(totalMainDuration)}`}
                  </span>
                </div>
              </div>

              {/* Right: Notes / Overview / Fullscreen */}
              <div className="flex items-center gap-2.5 text-[12.5px] shrink-0">
                <button
                  type="button"
                  onClick={() => setShowNotes((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 border transition-colors cursor-pointer whitespace-nowrap ${
                    showNotes
                      ? 'border-[#143A73] text-[#143A73] bg-[#EFF6FF] font-semibold'
                      : 'bg-white border-[#CBD5E1] hover:border-[#143A73]'
                  }`}
                >
                  <FileText className="w-3.5 h-3.5" />
                  演讲备注 (N)
                </button>
                <button
                  type="button"
                  onClick={() => setShowOverview(true)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-white border border-[#CBD5E1] hover:border-[#143A73] transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Grid className="w-3.5 h-3.5" />
                  概览 (G)
                </button>
                <button
                  type="button"
                  onClick={toggleFullscreen}
                  aria-label={isFullscreen ? '退出全屏' : '全屏演示'}
                  className="p-1.5 bg-white border border-[#CBD5E1] hover:border-[#143A73] transition-colors cursor-pointer"
                >
                  {isFullscreen ? (
                    <Minimize2 className="w-3.5 h-3.5" />
                  ) : (
                    <Maximize2 className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
            </div>

            {/* Collapsible Speaker Notes Drawer */}
            {showNotes && !isFullscreen && (
              <section
                aria-label="当前页演讲备注"
                className="mt-4 bg-white border border-[#CBD5E1] px-6 py-4"
              >
                <div className="flex items-center justify-between pb-2 border-b border-[#E2E8F0]">
                  <div className="flex items-center gap-3 text-[12.5px]">
                    <span className="font-bold text-[#143A73]">
                      第 {currentSlide.code} 页口播提示
                    </span>
                    <span className="font-mono-code tabular-nums text-[#64748B]">
                      {currentSlide.isAppendix
                        ? 'Q&A 备查'
                        : `${formatClock(currentTiming.startSec)}–${formatClock(currentTiming.endSec)} (${currentSlide.durationSec}s)`}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowNotes(false)}
                    className="text-[#64748B] hover:text-[#0F172A] cursor-pointer"
                    aria-label="关闭演讲备注"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <p className="mt-2.5 text-[14.5px] leading-[1.82] text-[#1E293B]">
                  {currentSlide.script}
                </p>
              </section>
            )}
          </div>
        )}

        {view === 'charts' && (
          <ChartGalleryView onJumpToSlide={jumpToSlideFromSecondary} />
        )}

        {view === 'script' && (
          <ScriptView onJumpToSlide={jumpToSlideFromSecondary} />
        )}

        {view === 'report' && <ReportView />}
      </main>

      {/* Slide Overview Modal (G) */}
      {showOverview && (
        <div
          className="fixed inset-0 z-50 bg-[#0F172A]/60 backdrop-blur-xs flex items-center justify-center p-6"
          onClick={() => setShowOverview(false)}
        >
          <div
            className="bg-white border border-[#CBD5E1] max-w-[1160px] w-full max-h-[86vh] overflow-y-auto p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-4 border-b border-[#E2E8F0]">
              <div>
                <h2 className="font-hei-display text-[20px] font-extrabold text-[#0F172A]">
                  全片概览（10 页五分钟主讲 + 4 页 Q&A 备查）
                </h2>
                <p className="text-[12.5px] text-[#64748B] mt-0.5">
                  点击任意页面立即跳转 · 按 Esc 关闭
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowOverview(false)}
                className="p-1.5 text-[#64748B] hover:text-[#0F172A] cursor-pointer"
                aria-label="关闭概览"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="mt-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
              {SLIDES.map((s, idx) => {
                const entry = timeline[idx];
                const isSelected = idx === slideIdx;
                const accentText = ACCENT_LABEL_COLOR[s.accent] ?? 'text-[#143A73]';
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      goTo(idx);
                      setShowOverview(false);
                    }}
                    className={`text-left p-3.5 bg-white text-[#0F172A] border transition-colors cursor-pointer flex flex-col justify-between ${
                      isSelected
                        ? 'border-[#143A73] ring-2 ring-[#143A73]/25 bg-[#F8FAFC]'
                        : 'border-[#E2E8F0] hover:border-[#143A73]'
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between text-[11px] font-mono-code tabular-nums">
                        <span className={`${accentText} font-bold`}>
                          {s.isAppendix ? `附录 ${s.code}` : `P${s.code}`}
                        </span>
                        <span className="text-[#64748B]">
                          {s.isAppendix
                            ? 'Q&A'
                            : `${formatClock(entry.startSec)}–${formatClock(entry.endSec)}`}
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] font-medium text-[#64748B] truncate">
                        {s.section}
                      </div>
                      <div className="mt-1.5 font-hei-display text-[13.5px] font-bold leading-snug line-clamp-2 text-[#0F172A]">
                        {s.title}
                      </div>
                    </div>
                    <p className="mt-2 pt-2 border-t border-[#F1F5F9] text-[11.5px] leading-snug line-clamp-2 text-[#475569]">
                      「{s.quote}」
                    </p>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
