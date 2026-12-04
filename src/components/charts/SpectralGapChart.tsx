import React, { useState } from 'react';
import { SPECTRAL_OCTAVES } from '../../data/slidesData';

const REGIONS = [
  { name: '平坦区（控噪）', ratio: 0.212, detail: '噪声抑制正常', color: '#64748B' },
  { name: '边缘区（轮廓）', ratio: 0.626, detail: '主边缘基本保住', color: '#143A73' },
  { name: '纹理区（细节）', ratio: 0.500, detail: '相关性 r = +0.608', color: '#C42B22' },
];

export const SpectralGapChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hovered, setHovered] = useState<number | null>(null);

  // Left: 5-Octave Radial Power Spectrum
  const x0 = 84;
  const y0 = 66;
  const w = 570;
  const h = 258;
  const maxY = 1.25;
  const yScale = (v: number) => y0 + h - (v / maxY) * h;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="径向功率谱比锁定最高倍频程缺口及分区域纹理诊断图"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="690" y1="22" x2="690" y2="398" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: RADIAL SPECTRAL OCTAVES ==================== */}
      <text x="24" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 径向功率谱比（重建 / 高清真值）
      </text>

      {/* Gridlines */}
      {[0, 0.25, 0.5, 0.75, 1.0, 1.2].map((tick) => {
        const y = yScale(tick);
        const isRef = tick === 1.0;
        return (
          <g key={tick}>
            <line
              x1={x0}
              y1={y}
              x2={x0 + w}
              y2={y}
              stroke={isRef ? '#143A73' : '#E2E8F0'}
              strokeWidth={isRef ? 1.8 : 1}
              strokeDasharray={isRef ? '6 4' : undefined}
            />
            <text
              x={x0 - 12}
              y={y + 5}
              textAnchor="end"
              fontSize="13.5"
              fontWeight={isRef ? '700' : '500'}
              fill={isRef ? '#143A73' : '#475569'}
              fontFamily="var(--font-mono)"
            >
              {tick.toFixed(2)}
            </text>
          </g>
        );
      })}

      <text x={x0 + w - 4} y={yScale(1.0) - 10} textAnchor="end" fontSize="13.5" fontWeight="700" fill="#143A73">
        高清真值基准 1.00
      </text>

      {/* Bars */}
      {SPECTRAL_OCTAVES.map((item, i) => {
        const slotW = w / SPECTRAL_OCTAVES.length;
        const barW = 64;
        const bx = x0 + i * slotW + (slotW - barW) / 2;
        const by = yScale(item.ratio);
        const bh = y0 + h - by;
        const active = hovered === i;
        const fill =
          item.status === 'gap'
            ? active ? '#991B1B' : '#C42B22'
            : item.status === 'mid'
              ? active ? '#92400E' : '#D97706'
              : active ? '#0D2954' : '#143A73';

        return (
          <g
            key={item.band}
            onMouseEnter={() => setHovered(i)}
            onMouseLeave={() => setHovered(null)}
            style={{ cursor: 'pointer' }}
          >
            <rect x={bx} y={by} width={barW} height={bh} fill={fill} rx="3" />
            <text
              x={bx + barW / 2}
              y={by - 10}
              textAnchor="middle"
              fontSize="16"
              fontWeight="700"
              fill={item.status === 'gap' ? '#C42B22' : '#0F172A'}
              fontFamily="var(--font-mono)"
            >
              {item.ratio.toFixed(3)}
            </text>
            <text
              x={bx + barW / 2}
              y={y0 + h + 24}
              textAnchor="middle"
              fontSize="13.5"
              fontWeight={item.status === 'gap' ? '700' : '600'}
              fill={item.status === 'gap' ? '#C42B22' : '#1E293B'}
              fontFamily="var(--font-mono)"
            >
              {item.band}
            </text>
            <text
              x={bx + barW / 2}
              y={y0 + h + 46}
              textAnchor="middle"
              fontSize="13"
              fontWeight={item.status === 'gap' ? '700' : '500'}
              fill={item.status === 'gap' ? '#C42B22' : '#64748B'}
            >
              {item.label}
            </text>
          </g>
        );
      })}

      {/* Baseline */}
      <line x1={x0} y1={y0 + h} x2={x0 + w} y2={y0 + h} stroke="#0F172A" strokeWidth="1.5" />
      <text x={x0 + w / 2} y="402" textAnchor="middle" fontSize="13.5" fill="#475569">
        空间频率倍频程（中低频 1/64–1/8 已全部 ≥1.007，唯一缺口锁死 1/4–1/2）
      </text>

      {/* ==================== RIGHT: REGIONAL & GAIN PROOF ==================== */}
      <text x="720" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 细节缺失 ≠ 欠锐化（a* = 0.86）
      </text>

      {/* Regional bars */}
      <text x="720" y="66" fontSize="14" fontWeight="700" fill="#334155">
        分区域高频能量比
      </text>

      {REGIONS.map((reg, idx) => {
        const ry = 84 + idx * 54;
        const barX = 720;
        const barMax = 285;
        const bw = reg.ratio * barMax;
        return (
          <g key={reg.name}>
            <text x={barX} y={ry + 12} fontSize="14" fontWeight="700" fill="#0F172A">
              {reg.name}
            </text>
            <text x={barX + barMax + 80} y={ry + 12} textAnchor="end" fontSize="13" fill="#475569">
              {reg.detail}
            </text>
            <rect x={barX} y={ry + 20} width={barMax} height="16" fill="#F1F5F9" rx="3" />
            <rect x={barX} y={ry + 20} width={bw} height="16" fill={reg.color} rx="3" />
            <text
              x={barX + bw + 10}
              y={ry + 33}
              fontSize="14.5"
              fontWeight="700"
              fill={reg.color}
              fontFamily="var(--font-mono)"
            >
              {reg.ratio.toFixed(3)}
            </text>
          </g>
        );
      })}

      {/* Divider */}
      <line x1="720" y1="256" x2="1096" y2="256" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* Linear gain vs naive sharpening box */}
      <rect x="720" y="274" width="376" height="122" fill="#FEF2F2" stroke="#FECACA" strokeWidth="1.2" rx="4" />
      <text x="738" y="302" fontSize="15.5" fontWeight="700" fill="#C42B22">
        为何不能靠“简单锐化”补高频？
      </text>
      <text x="738" y="330" fontSize="14" fontWeight="600" fill="#1E293B">
        • 最优全局线性增益：<tspan fill="#C42B22" fontWeight="700" fontFamily="var(--font-mono)">a* = 0.86 &lt; 1</tspan>
      </text>
      <text x="738" y="356" fontSize="14" fill="#334155">
        • 暴力锐化：MUSIQ 虚推至 <tspan fontWeight="700" fontFamily="var(--font-mono)">57.28</tspan>
      </text>
      <text x="738" y="382" fontSize="14" fontWeight="700" fill="#C42B22">
        • 代价：纹理相关性反跌 0.608 → 0.604
      </text>
    </svg>
  );
};
