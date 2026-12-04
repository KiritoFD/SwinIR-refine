import React, { useState } from 'react';
import { ROOFLINE_POINTS, UNET_SHAPE_COMPARE } from '../../data/slidesData';

export const RooflineShapeChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredPt, setHoveredPt] = useState<string | null>(null);
  const [hoveredLvl, setHoveredLvl] = useState<number | null>(null);

  // Left Panel: RTX 4090 Roofline (Log-Log)
  const lX0 = 76;
  const lY0 = 58;
  const lW = 508;
  const lH = 270;
  const logXMin = Math.log10(5);
  const logXMax = Math.log10(26000);
  const logYMin = Math.log10(3.2);
  const logYMax = Math.log10(250);
  const xLog = (ai: number) => lX0 + ((Math.log10(ai) - logXMin) / (logXMax - logXMin)) * lW;
  const yLog = (tf: number) => lY0 + lH - ((Math.log10(tf) - logYMin) / (logYMax - logYMin)) * lH;

  const ridgeX = xLog(164);
  const ridgeY = yLog(165.2);
  const memStartAI = 3.2 / 1.008;
  const memStartX = xLog(Math.max(5, memStartAI));
  const memStartY = yLog(Math.max(5, memStartAI) * 1.008);

  // Right Panel: 1:1:2:8 vs 1:2:4:4
  const rX0 = 678;
  const rY0 = 86;
  const rW = 416;
  const rH = 236;
  const yPct = (pct: number) => rY0 + rH - (pct / 100) * rH;

  const pointColors: Record<string, string> = {
    unet_wide: '#143A73',
    delivery: '#0D6E68',
    unet_narrow: '#64748B',
    dit: '#C42B22',
    mamba: '#B45309',
  };

  // Carefully hand-tuned non-overlapping label anchor coordinates
  const labelPos: Record<string, { x: number; y: number; anchor: 'start' | 'end' }> = {
    unet_wide: { x: xLog(12422) - 16, y: yLog(57.4) - 22, anchor: 'end' },
    dit: { x: xLog(1962) - 14, y: yLog(50.8) - 4, anchor: 'end' },
    delivery: { x: xLog(12422) - 16, y: yLog(33.1) + 4, anchor: 'end' },
    unet_narrow: { x: xLog(6200) - 14, y: yLog(15.3) + 6, anchor: 'end' },
    mamba: { x: xLog(22) + 14, y: yLog(5.9) - 10, anchor: 'start' },
  };

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="RTX 4090 统一口径 Roofline 真机算效与 1:2:4:4 通道推导图"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="612" y1="20" x2="612" y2="400" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: RTX 4090 ROOFLINE ==================== */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. RTX 4090 真机 Roofline（fwd+bwd 统一口径）
      </text>

      {/* Compute-bound region tint */}
      <rect x={ridgeX} y={lY0} width={lX0 + lW - ridgeX} height={lH} fill="#F8FAFC" />
      <text x={ridgeX + 10} y={ridgeY + 20} fontSize="13" fontWeight="700" fill="#475569">
        计算受限区（AI &gt; 164）
      </text>

      {/* Y log ticks */}
      {[5, 10, 30, 100, 165.2].map((tf) => {
        const y = yLog(tf);
        return (
          <g key={tf}>
            <line x1={lX0} y1={y} x2={lX0 + lW} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={lX0 - 10} y={y + 4.5} textAnchor="end" fontSize="13" fill="#475569" fontFamily="var(--font-mono)">
              {tf === 165.2 ? '165' : tf}
            </text>
          </g>
        );
      })}

      {/* X log ticks */}
      {[10, 100, 1000, 10000].map((ai) => {
        const x = xLog(ai);
        return (
          <g key={ai}>
            <line x1={x} y1={lY0} x2={x} y2={lY0 + lH} stroke="#E2E8F0" strokeWidth="1" />
            <text x={x} y={lY0 + lH + 22} textAnchor="middle" fontSize="13" fontWeight="600" fill="#334155" fontFamily="var(--font-mono)">
              10{ai === 10 ? '¹' : ai === 100 ? '²' : ai === 1000 ? '³' : '⁴'}
            </text>
          </g>
        );
      })}

      {/* Ridge line */}
      <line x1={ridgeX} y1={lY0} x2={ridgeX} y2={lY0 + lH} stroke="#C42B22" strokeWidth="1.5" strokeDasharray="5 4" />
      <text x={ridgeX - 8} y={lY0 + 36} textAnchor="end" fontSize="13" fontWeight="700" fill="#C42B22" fontFamily="var(--font-mono)">
        I★=164
      </text>

      {/* Roofline ceiling */}
      <polyline
        points={`${memStartX},${memStartY} ${ridgeX},${ridgeY} ${lX0 + lW},${ridgeY}`}
        fill="none"
        stroke="#143A73"
        strokeWidth="2.8"
      />
      <text x={lX0 + lW - 4} y={ridgeY - 8} textAnchor="end" fontSize="13" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
        BF16 峰值 165.2 TFLOPS · 1008 GB/s
      </text>

      {/* Data points + clean non-overlapping labels */}
      {ROOFLINE_POINTS.map((pt) => {
        const cx = xLog(pt.ai);
        const cy = yLog(pt.tflops);
        const col = pointColors[pt.group];
        const pos = labelPos[pt.group];
        const active = hoveredPt === pt.short;

        return (
          <g
            key={pt.short}
            onMouseEnter={() => setHoveredPt(pt.short)}
            onMouseLeave={() => setHoveredPt(null)}
            style={{ cursor: 'pointer' }}
          >
            <circle cx={cx} cy={cy} r={active ? 8.5 : 6.5} fill={col} stroke="#FFFFFF" strokeWidth="2.2" />
            <text x={pos.x} y={pos.y} textAnchor={pos.anchor} fontSize="13.8" fontWeight="700" fill={col}>
              {pt.short} ({pt.group === 'mamba' ? '≥' : ''}{pt.mfu}%)
            </text>
            <text x={pos.x} y={pos.y + 17} textAnchor={pos.anchor} fontSize="12" fill="#475569" fontFamily="var(--font-mono)">
              {pt.group === 'dit' ? '31.7 img/s · 64% n²' : pt.note}
            </text>
          </g>
        );
      })}

      {/* Axes */}
      <line x1={lX0} y1={lY0} x2={lX0} y2={lY0 + lH} stroke="#0F172A" strokeWidth="1.5" />
      <line x1={lX0} y1={lY0 + lH} x2={lX0 + lW} y2={lY0 + lH} stroke="#0F172A" strokeWidth="1.5" />
      <text x={lX0 + lW / 2} y="376" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#334155">
        算术强度 Arithmetic Intensity (FLOP / byte)
      </text>
      <text x="22" y={lY0 + lH / 2} textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#334155" transform={`rotate(-90 22 ${lY0 + lH / 2})`}>
        实测 TFLOPS
      </text>
      <text x="20" y="404" fontSize="13" fontWeight="700" fill="#0D6E68">
        U-Net b128 (34.7%) &gt; DiT-S (30.8%)；交付 b64 单图仅 141.6 vs 1604.6 GFLOP（快 7.4×）
      </text>

      {/* ==================== RIGHT: 1:2:4:4 ANALYTICAL CHANNEL DERIVATION ==================== */}
      <text x="640" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 标度律推导 c_l · s_l = 8192 → 1:2:4:4
      </text>

      {/* Inline Legend */}
      <rect x="640" y="48" width="14" height="14" fill="#94A3B8" rx="2" />
      <text x="660" y="60" fontSize="13.5" fontWeight="600" fill="#475569">
        旧 1:1:2:8 (36.9M · L4 占 91.4%)
      </text>
      <rect x="910" y="48" width="14" height="14" fill="#0D6E68" rx="2" />
      <text x="930" y="60" fontSize="13.5" fontWeight="700" fill="#0D6E68">
        1:2:4:4 (18.7M)
      </text>

      {/* Gridlines */}
      {[0, 25, 50, 75, 100].map((tick) => {
        const y = yPct(tick);
        return (
          <g key={tick}>
            <line x1={rX0} y1={y} x2={rX0 + rW} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={rX0 - 10} y={y + 4.5} textAnchor="end" fontSize="13" fill="#475569" fontFamily="var(--font-mono)">
              {tick}%
            </text>
          </g>
        );
      })}

      {/* Grouped Bars */}
      {UNET_SHAPE_COMPARE.map((row, i) => {
        const slotW = rW / UNET_SHAPE_COMPARE.length;
        const barW = 32;
        const cx = rX0 + i * slotW + slotW / 2;
        const yOld = yPct(row.old1128);
        const yOpt = yPct(row.opt1244);
        const active = hoveredLvl === i;

        return (
          <g
            key={row.level}
            onMouseEnter={() => setHoveredLvl(i)}
            onMouseLeave={() => setHoveredLvl(null)}
            style={{ cursor: 'pointer' }}
          >
            <rect
              x={cx - barW - 3}
              y={yOld}
              width={barW}
              height={rY0 + rH - yOld}
              fill={active ? '#64748B' : '#94A3B8'}
              rx="2.5"
            />
            <text
              x={cx - barW / 2 - 3}
              y={yOld - 7}
              textAnchor="middle"
              fontSize="13"
              fontWeight="600"
              fill="#475569"
              fontFamily="var(--font-mono)"
            >
              {row.old1128}%
            </text>

            <rect
              x={cx + 3}
              y={yOpt}
              width={barW}
              height={rY0 + rH - yOpt}
              fill={active ? '#09524D' : '#0D6E68'}
              rx="2.5"
            />
            <text
              x={cx + barW / 2 + 3}
              y={yOpt - 7}
              textAnchor="middle"
              fontSize="13.5"
              fontWeight="700"
              fill="#0D6E68"
              fontFamily="var(--font-mono)"
            >
              {row.opt1244}%
            </text>

            <text x={cx} y={rY0 + rH + 22} textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0F172A" fontFamily="var(--font-mono)">
              {row.level}
            </text>
            <text x={cx} y={rY0 + rH + 42} textAnchor="middle" fontSize="13" fontWeight="600" fill="#143A73" fontFamily="var(--font-mono)">
              FLOPs {row.flopsPct}%
            </text>
          </g>
        );
      })}

      <line x1={rX0} y1={rY0 + rH} x2={rX0 + rW} y2={rY0 + rH} stroke="#0F172A" strokeWidth="1.5" />
      <text x="640" y="404" fontSize="13.2" fill="#475569" fontFamily="var(--font-mono)">
        P∝Σc² · F∝Σc²s² · M∝Σcs² → 前三级算力各稳 30.8%
      </text>
    </svg>
  );
};
