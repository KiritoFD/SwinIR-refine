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
      <header className="pb-6 border-b border-[#E0DDD5] flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-[11px] tracking-[0.14em] uppercase text-[#163A70] font-semibold">
            PUBLICATION-GRADE VECTOR FIGURES · 7 CORE PLATES
          </p>
          <h1 className="mt-1.5 font-serif-editorial text-[28px] font-bold text-[#14181F]">
            精修图表图谱（Tufte / Nature 风格矢量重绘）
          </h1>
          <p className="mt-1.5 text-[14px] text-[#4B5563] max-w-2xl leading-relaxed">
            全部 7 组核心图表均基于项目 <span className="font-mono-code text-[12.5px]">RESULT_LEDGER.md</span> 与{' '}
            <span className="font-mono-code text-[12.5px]">docs/INFRA.md</span> 原始实验数据矢量重绘，清除重叠注释与粗边框，并同步导出高清版嵌入 PPTX。
          </p>
        </div>
        <div className="text-[12px] text-[#656E7C] font-mono-code tabular-nums shrink-0">
          共 7 幅核心矢量图 · 支持交互读数与 SVG 导出
        </div>
      </header>

      <div className="mt-8 space-y-10">
        {CHART_CATALOG.map((item) => {
          const slideIdx = SLIDES.findIndex((s) => s.code === item.slideCode);
          return (
            <section
              key={item.id}
              className="pb-10 border-b border-[#E0DDD5] last:border-b-0"
            >
              <div className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2 mb-3">
                <div>
                  <div className="flex items-center gap-2.5 text-[11.5px] font-mono-code text-[#656E7C]">
                    <span className="font-semibold text-[#163A70]">{item.code}</span>
                    <span>·</span>
                    <span>对应演示第 {item.slideCode} 页</span>
                  </div>
                  <h2 className="mt-1 font-serif-editorial text-[20px] font-bold text-[#14181F]">
                    {item.title}
                  </h2>
                </div>
                <div className="flex items-center gap-4 shrink-0 text-[12.5px]">
                  {slideIdx >= 0 && (
                    <button
                      type="button"
                      onClick={() => onJumpToSlide(slideIdx)}
                      className="inline-flex items-center gap-1 text-[#163A70] hover:underline font-medium cursor-pointer"
                    >
                      跳至第 {item.slideCode} 页
                      <ArrowUpRight className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDownloadSvg(item.id, item.code)}
                    className="inline-flex items-center gap-1 text-[#333C4A] hover:text-[#14181F] hover:underline cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    导出 SVG
                  </button>
                </div>
              </div>

              <div className="bg-white border border-[#E0DDD5] p-4 shadow-[0_6px_24px_rgba(20,24,31,0.04)]">
                <ChartRenderer
                  chartId={item.id}
                  id={`gallery-chart-${item.id}`}
                  className="w-full h-auto"
                />
              </div>

              <p className="mt-2.5 text-[13px] leading-relaxed text-[#4B5563]">
                {item.caption}
              </p>
            </section>
          );
        })}
      </div>
    </div>
  );
};
