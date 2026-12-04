import React, { useState } from 'react';
import { NEGATIVE_ROUTES } from '../../data/slidesData';

export const NegativeLedgerChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);

  const labelEnd = 264;
  const barX0 = 278;
  const barW = 474;
  const minVal = 26.0;
  const maxVal = 34.8;
  const xVal = (v: number) => barX0 + ((v - minVal) / (maxVal - minVal)) * barW;
  const startY = 64;
  const rowH = 29.5;

  const kindColor: Record<string, string> = {
    ref: '#143A73',
    split: '#0D6E68',
    anchor: '#475569',
    mamba: '#B45309',
    gen: '#C42B22',
  };

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="390对实拍数据下流行分支与负面路线同协议定量止损账本"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />

      {/* Header */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        同协议止损账本：生成式流匹配、GAN、拆网与 Mamba 实测落差（A-strict PSNR-Y）
      </text>

      {/* Column headers */}
      <text x={labelEnd} y="56" textAnchor="end" fontSize="12.5" fontWeight="700" fill="#64748B">
        实验分支 / 路线
      </text>
      <text x="842" y="56" textAnchor="end" fontSize="12.5" fontWeight="700" fill="#64748B">
        PSNR / 落差
      </text>
      <text x="866" y="56" fontSize="12.5" fontWeight="700" fill="#64748B">
        物理 / 工程止损根因
      </text>

      {/* Vertical gridlines */}
      {[27, 29, 31, 33, 34.41].map((tick) => {
        const x = xVal(tick);
        return (
          <g key={tick}>
            <line x1={x} y1={startY - 6} x2={x} y2={startY + NEGATIVE_ROUTES.length * rowH} stroke="#E2E8F0" strokeWidth="1" />
            <text x={x} y={startY + NEGATIVE_ROUTES.length * rowH + 18} textAnchor="middle" fontSize="12.5" fill="#475569" fontFamily="var(--font-mono)">
              {tick === 34.41 ? '34.41' : tick}
            </text>
          </g>
        );
      })}

      {/* Bicubic 31.73 dashed floor */}
      <line
        x1={xVal(31.73)}
        y1={startY - 12}
        x2={xVal(31.73)}
        y2={startY + NEGATIVE_ROUTES.length * rowH + 2}
        stroke="#C42B22"
        strokeWidth="1.8"
        strokeDasharray="5 4"
      />
      <text x={xVal(31.73) - 8} y={startY - 12} textAnchor="end" fontSize="12.5" fontWeight="800" fill="#C42B22">
        Bicubic 地板 31.73 dB
      </text>

      {NEGATIVE_ROUTES.map((row, idx) => {
        const y = startY + idx * rowH;
        const w = Math.max(10, xVal(row.psnr) - barX0);
        const col = kindColor[row.kind];
        const active = hoveredRow === idx;
        const isRef = row.kind === 'ref';
        const belowBicubic = row.psnr < 31.73;

        return (
          <g
            key={row.name}
            onMouseEnter={() => setHoveredRow(idx)}
            onMouseLeave={() => setHoveredRow(null)}
            style={{ cursor: 'pointer' }}
          >
            {(isRef || active) && (
              <rect
                x="14"
                y={y - 2}
                width="1092"
                height={rowH - 2}
                fill={isRef ? '#EFF6FF' : '#F8FAFC'}
                rx="4"
              />
            )}
            <text
              x={labelEnd}
              y={y + 18.5}
              textAnchor="end"
              fontSize="13.5"
              fontWeight={isRef ? '800' : '600'}
              fill={isRef ? '#143A73' : belowBicubic ? '#991B1B' : '#1E293B'}
            >
              {row.name}
            </text>

            <rect
              x={barX0}
              y={y + 5}
              width={w}
              height="17"
              fill={col}
              opacity={active ? 1 : isRef ? 0.96 : 0.85}
              rx="3"
            />

            <text
              x="842"
              y={y + 18.5}
              textAnchor="end"
              fontSize="13.2"
              fontWeight="700"
              fill={isRef ? '#143A73' : col}
              fontFamily="var(--font-mono)"
            >
              {row.psnr.toFixed(2)} ({isRef ? '基准' : `${row.delta.toFixed(2)}`})
            </text>

            <text x="866" y={y + 18.5} fontSize="13" fontWeight={belowBicubic ? '700' : '600'} fill={belowBicubic ? '#991B1B' : '#334155'}>
              {row.cause}
            </text>
          </g>
        );
      })}

      {/* Footer note */}
      <text x="20" y="408" fontSize="13" fontWeight="700" fill="#143A73">
        另记：可靠性掩码加权实测 −0.0067 dB 亦同步淘汰；6 条生成/拆网/Mamba 路线全部果断止损，算力聚焦 WaveSR 主线。
      </text>
    </svg>
  );
};
