import React from 'react';
import { ArrowUpRight, Download } from 'lucide-react';
import { SLIDES, type ChartId } from '../data/slidesData';
import { CHART_CATALOG, ChartRenderer } from './charts';

interface ChartGalleryViewProps {
  onJumpToSlide: (index: number) => void;
}

export const ChartGalleryView: React.FC<ChartGalleryViewProps> = ({ onJumpToSlide }) => {
  const handleDownloadSvg = (chartId: ChartId, code: string) => {
    const svgEl = document.getElementById(`gallery-chart-${chartId}`);
    if (!svgEl) return;
    const clone = svgEl.cloneNode(true) as SVGSVGElement;
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    const serialized = new XMLSerializer().serializeToString(clone);
    const blob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `WaveSR_${code.replace(/\s+/g, '')}_${chartId}.svg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="max-w-[1160px] mx-auto px-6 py-10">
      <header className="pb-6 border-b border-[#E2E8F0] flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-[11.5px] tracking-[0.1em] uppercase text-[#143A73] font-bold">
            CLASSROOM-GRADE VECTOR FIGURES · 10 DEDICATED PLATES
          </p>
          <h1 className="mt-1.5 font-hei-display text-[28px] font-extrabold text-[#0F172A]">
            精修图表图谱（7 幅主讲核心图 + 3 幅附录备查图）
          </h1>
          <p className="mt-1.5 text-[14px] text-[#475569] max-w-2xl leading-relaxed">
            全部 10 组图表均基于项目 <span className="font-mono-code text-[12.5px]">RESULT_LEDGER.md</span> 与{' '}
            <span className="font-mono-code text-[12.5px]">docs/INFRA.md</span> 原始实验数据重绘，纯白底鸿蒙黑体零重叠排版，并同步以 2× 高清 PNG 嵌入 PPTX 与 Word 报告。
          </p>
        </div>
        <div className="text-[12.5px] text-[#64748B] font-mono-code tabular-nums shrink-0">
          共 10 幅独立矢量图 · 支持 SVG 导出
        </div>
      </header>

      <div className="mt-8 space-y-10">
        {CHART_CATALOG.map((item) => {
          const slideIdx = SLIDES.findIndex((s) => s.code === item.slideCode);
          return (
            <section
              key={item.id}
              className="pb-10 border-b border-[#E2E8F0] last:border-b-0"
            >
              <div className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2 mb-3">
                <div>
                  <div className="flex items-center gap-2.5 text-[12px] font-mono-code text-[#64748B]">
                    <span className="font-bold text-[#143A73]">{item.code}</span>
                    <span>·</span>
                    <span>对应演示第 {item.slideCode} 页</span>
                  </div>
                  <h2 className="mt-1 font-hei-display text-[20px] font-extrabold text-[#0F172A]">
                    {item.title}
                  </h2>
                </div>
                <div className="flex items-center gap-4 shrink-0 text-[12.5px]">
                  {slideIdx >= 0 && (
                    <button
                      type="button"
                      onClick={() => onJumpToSlide(slideIdx)}
                      className="inline-flex items-center gap-1 text-[#143A73] hover:underline font-semibold cursor-pointer whitespace-nowrap"
                    >
                      跳至第 {item.slideCode} 页
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDownloadSvg(item.id, item.code)}
                    className="inline-flex items-center gap-1 text-[#334155] hover:text-[#0F172A] hover:underline cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    导出 SVG
                  </button>
                </div>
              </div>

              <div className="bg-white border border-[#CBD5E1] p-3 shadow-[0_6px_24px_rgba(15,23,42,0.04)]">
                <ChartRenderer
                  chartId={item.id}
                  id={`gallery-chart-${item.id}`}
                  className="w-full h-auto"
                />
              </div>

              <p className="mt-2.5 text-[13.5px] leading-relaxed text-[#475569]">
                {item.caption}
              </p>
            </section>
          );
        })}
      </div>
    </div>
  );
};
