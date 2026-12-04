import React, { useState } from 'react';
import { GRID_MISALIGNMENT, SHIFT_SENSITIVITY } from '../../data/slidesData';

export const ShiftWallsChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hovered, setHovered] = useState<number | null>(null);

  // Left: Subpixel Shift Sensitivity Curve
  const x0 = 84;
  const y0 = 62;
  const w = 550;
  const h = 270;
  const xMin = 0.14;
  const xMax = 1.08;
  const yMin = 25.5;
  const yMax = 42.5;
  const xScale = (px: number) => x0 + ((px - xMin) / (xMax - xMin)) * w;
  const yScale = (db: number) => y0 + h - ((db - yMin) / (yMax - yMin)) * h;

  const polylinePts = SHIFT_SENSITIVITY.map((d) => `${xScale(d.px)},${yScale(d.psnr)}`).join(' ');

  // Custom well-separated label offsets for each of the 5 data points
  const pointOffsets: Record<number, { dx: number; dy: number; anchor: 'start' | 'end' | 'middle' }> = {
    0.2: { dx: 12, dy: -12, anchor: 'start' },
    0.3: { dx: 12, dy: -14, anchor: 'start' },
    0.4: { dx: -12, dy: 20, anchor: 'end' },
    0.5: { dx: 12, dy: -10, anchor: 'start' },
    1.0: { dx: -8, dy: -20, anchor: 'end' },
  };

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="三墙误差分解与亚像素斑块错位敏感度及加密网格诊断图"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="668" y1="22" x2="668" y2="398" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: SUBPIXEL SHIFT SENSITIVITY ==================== */}
      <text x="24" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 亚像素配准位移敏感度与 ×2 经验参考带
      </text>

      {/* Y Gridlines */}
      {[27.5, 30.0, 32.5, 35.0, 37.5, 40.0].map((db) => {
        const y = yScale(db);
        return (
          <g key={db}>
            <line x1={x0} y1={y} x2={x0 + w} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={x0 - 12} y={y + 5} textAnchor="end" fontSize="13.5" fill="#475569" fontFamily="var(--font-mono)">
              {db.toFixed(1)}
            </text>
          </g>
        );
      })}

      {/* Ideal Bandwidth + Noise line at 40.1 dB */}
      <line
        x1={x0}
        y1={yScale(40.1)}
        x2={x0 + w}
        y2={yScale(40.1)}
        stroke="#64748B"
        strokeWidth="1.4"
        strokeDasharray="6 4"
      />
      <text x={x0 + w - 4} y={yScale(40.1) - 8} textAnchor="end" fontSize="13.5" fontWeight="700" fill="#475569">
        带宽+噪声无错位 40.1 dB（MAD 噪底 49.05 dB）
      </text>

      {/* Empirical Reference Band 34.4 - 35.7 dB */}
      <rect
        x={x0}
        y={yScale(35.7)}
        width={w}
        height={yScale(34.4) - yScale(35.7)}
        fill="#F59E0B"
        fillOpacity="0.18"
      />
      <text x={x0 + w - 4} y={yScale(35.7) - 8} textAnchor="end" fontSize="13.5" fontWeight="700" fill="#B45309">
        ×2 参考带 34.4–35.7 dB（0.3–0.4 px）
      </text>

      {/* WaveSR Actual Dashed Line 34.46 dB */}
      <line
        x1={x0}
        y1={yScale(34.46)}
        x2={x0 + w}
        y2={yScale(34.46)}
        stroke="#0D6E68"
        strokeWidth="2"
        strokeDasharray="8 4"
      />
      <text
        x={x0 + w - 4}
        y={yScale(34.46) + 20}
        textAnchor="end"
        fontSize="14.5"
        fontWeight="700"
        fill="#0D6E68"
        fontFamily="var(--font-mono)"
      >
        WaveSR 实测 34.46 dB
      </text>

      {/* Sensitivity Polyline */}
      <polyline points={polylinePts} fill="none" stroke="#143A73" strokeWidth="3" strokeLinejoin="round" />

      {/* Data Points */}
      {SHIFT_SENSITIVITY.map((pt, i) => {
        const cx = xScale(pt.px);
        const cy = yScale(pt.psnr);
        const active = hovered === i;
        const off = pointOffsets[pt.px];
        return (
          <g
            key={pt.px}
            onMouseEnter={() => setHovered(i)}
            onMouseLeave={() => setHovered(null)}
            style={{ cursor: 'pointer' }}
          >
            <circle cx={cx} cy={cy} r={active ? 8 : 6} fill="#FFFFFF" stroke="#143A73" strokeWidth="3" />
            <text
              x={cx + off.dx}
              y={cy + off.dy}
              textAnchor={off.anchor}
              fontSize="14.5"
              fontWeight="700"
              fill="#143A73"
              fontFamily="var(--font-mono)"
            >
              {pt.psnr.toFixed(2)} dB
            </text>
          </g>
        );
      })}

      {/* X Axis Ticks */}
      {[0.2, 0.4, 0.6, 0.8, 1.0].map((px) => {
        const x = xScale(px);
        return (
          <g key={px}>
            <line x1={x} y1={y0 + h} x2={x} y2={y0 + h + 6} stroke="#0F172A" strokeWidth="1.5" />
            <text x={x} y={y0 + h + 25} textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#1E293B" fontFamily="var(--font-mono)">
              {px.toFixed(1)} px
            </text>
          </g>
        );
      })}
      <line x1={x0} y1={y0 + h} x2={x0 + w} y2={y0 + h} stroke="#0F172A" strokeWidth="1.5" />
      <text x={x0 + w / 2} y="402" textAnchor="middle" fontSize="13.5" fill="#475569">
        亚像素傅里叶相移残差（PSNR-Y, dB）
      </text>
      <text
        x="26"
        y={y0 + h / 2}
        textAnchor="middle"
        fontSize="13.5"
        fontWeight="600"
        fill="#475569"
        transform={`rotate(-90 26 ${y0 + h / 2})`}
      >
        PSNR-Y (dB)
      </text>

      {/* ==================== RIGHT: 4x4 vs 8x8 PATCHWISE GRID PROOF ==================== */}
      <text x="698" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 加密网格证伪“平滑径向畸变”
      </text>

      <text x="698" y="68" fontSize="14" fontWeight="600" fill="#475569">
        局部偏离全局仿射位移残差（px）
      </text>

      {GRID_MISALIGNMENT.map((row, idx) => {
        const ry = 88 + idx * 66;
        const maxBarW = 248;
        const bw = Math.max(10, (row.px / 0.56) * maxBarW);
        const fill = row.kind === 'peak' ? '#C42B22' : row.kind === 'mid' ? '#D97706' : '#94A3B8';
        return (
          <g key={row.label}>
            <text x="698" y={ry + 14} fontSize="14.5" fontWeight="700" fill={row.kind === 'peak' ? '#C42B22' : '#0F172A'}>
              {row.label}
            </text>
            <text x="1096" y={ry + 14} textAnchor="end" fontSize="13.5" fill="#475569">
              {row.detail}
            </text>
            <rect x="698" y={ry + 24} width={maxBarW} height="22" fill="#F1F5F9" rx="3" />
            <rect x="698" y={ry + 24} width={bw} height="22" fill={fill} rx="3" />
            <text
              x={698 + bw + 10}
              y={ry + 40}
              fontSize="14.5"
              fontWeight="700"
              fill={fill}
              fontFamily="var(--font-mono)"
            >
              {row.px.toFixed(3)} px ({row.multiple})
            </text>
          </g>
        );
      })}

      {/* Bottom physical conclusion box */}
      <rect x="698" y="294" width="398" height="102" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.2" rx="4" />
      <text x="716" y="322" fontSize="15" fontWeight="700" fill="#143A73">
        关键物理判据：非平滑斑块状错位
      </text>
      <text x="716" y="350" fontSize="13.5" fill="#1E293B">
        • 网格越加密，残差反而翻倍（0.255 → 0.476 px）
      </text>
      <text x="716" y="376" fontSize="13.5" fill="#1E293B">
        • 径向距离回归斜率由 <tspan fontFamily="var(--font-mono)" fontWeight="700">+2.28</tspan> 骤变为 <tspan fontFamily="var(--font-mono)" fontWeight="700" fill="#C42B22">−0.56</tspan>
      </text>
    </svg>
  );
};
