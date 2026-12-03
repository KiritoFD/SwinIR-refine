import React, { useState } from 'react';
import { ROOFLINE_POINTS, WALLCLOCK_128M } from '../../data/slidesData';

export const RooflineChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredPoint, setHoveredPoint] = useState<string | null>(null);
  const [hoveredBar, setHoveredBar] = useState<number | null>(null);

  // Left: Log-Log Roofline
  const lX0 = 60;
  const lY0 = 46;
  const lW = 420;
  const lH = 228;
  const logXMin = Math.log10(3);
  const logXMax = Math.log10(28000);
  const logYMin = Math.log10(2.5);
  const logYMax = Math.log10(260);
  const xLog = (ai: number) => lX0 + ((Math.log10(ai) - logXMin) / (logXMax - logXMin)) * lW;
  const yLog = (tf: number) => lY0 + lH - ((Math.log10(tf) - logYMin) / (logYMax - logYMin)) * lH;

  const ridgeX = xLog(164);
  const ridgeY = yLog(165.2);
  // Memory roof: TFLOPS = 1.008 * AI (since 1008 GB/s = 1.008 TB/s)
  const memStartAI = 2.5 / 1.008;
  const memStartX = xLog(Math.max(3, memStartAI));
  const memStartY = yLog(Math.max(3, memStartAI) * 1.008);

  // Right: 1.28M Sample Wall-Clock Bar Chart
  const rX0 = 656;
  const rY0 = 52;
  const rW = 292;
  const maxHours = 45;
  const barH = 22;
  const rowGap = 32;

  const pointColors: Record<string, string> = {
    unet_wide: '#163A70',
    delivery: '#0F6B66',
    unet_narrow: '#64748B',
    dit: '#B83227',
    mamba: '#9A3412',
  };

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="RTX 4090 Roofline 算效剖析与 1.28M 样本训练工时对照图"
    >
      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />
      <line x1="504" y1="22" x2="504" y2="318" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: RTX 4090 ROOFLINE ==================== */}
      <text x="20" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. RTX 4090 Roofline（统一 fwd+bwd 完整训练步）
      </text>

      {/* Compute-bound subtle shading */}
      <rect x={ridgeX} y={lY0} width={lX0 + lW - ridgeX} height={lH} fill="#F8F7F4" />
      <text x={ridgeX + 8} y={ridgeY + 15} fontSize="9.2" fontWeight="600" fill="#656E7C">
        计算受限区（AI &gt; 164）
      </text>

      {/* Y log ticks */}
      {[5, 10, 30, 100, 165.2].map((tf) => {
        const y = yLog(tf);
        return (
          <g key={tf}>
            <line x1={lX0} y1={y} x2={lX0 + lW} y2={y} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={lX0 - 7} y={y + 3.5} textAnchor="end" fontSize="9.8" fill="#7B8492" fontFamily="var(--font-mono)">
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
            <line x1={x} y1={lY0} x2={x} y2={lY0 + lH} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={x} y={lY0 + lH + 16} textAnchor="middle" fontSize="9.8" fill="#475569" fontFamily="var(--font-mono)">
              10{ai === 10 ? '¹' : ai === 100 ? '²' : ai === 1000 ? '³' : '⁴'}
            </text>
          </g>
        );
      })}

      {/* Ridge vertical rule */}
      <line x1={ridgeX} y1={lY0} x2={ridgeX} y2={lY0 + lH} stroke="#B83227" strokeWidth="1.1" strokeDasharray="4 3" />
      <text x={ridgeX - 5} y={lY0 + lH - 6} textAnchor="end" fontSize="9.5" fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">
        I★ = 164
      </text>

      {/* Roofline ceiling polyline */}
      <polyline
        points={`${memStartX},${memStartY} ${ridgeX},${ridgeY} ${lX0 + lW},${ridgeY}`}
        fill="none"
        stroke="#163A70"
        strokeWidth="2.4"
      />
      <text x={lX0 + lW - 4} y={ridgeY - 6} textAnchor="end" fontSize="9.8" fontWeight="700" fill="#163A70" fontFamily="var(--font-mono)">
        BF16 峰值 165.2 TFLOPS · 1008 GB/s
      </text>

      {/* Data points with clean non-overlapping direct labels */}
      {ROOFLINE_POINTS.map((pt) => {
        const cx = xLog(pt.ai);
        const cy = yLog(pt.tflops);
        const col = pointColors[pt.group];
        const isHover = hoveredPoint === pt.short;

        // Custom uncluttered label placements
        let lx = cx - 12;
        let ly = cy + 4;
        let anchor: 'start' | 'end' = 'end';
        if (pt.group === 'dit') {
          lx = cx - 12;
          ly = cy - 4;
          anchor = 'end';
        } else if (pt.group === 'unet_wide') {
          lx = cx - 12;
          ly = cy - 22;
          anchor = 'end';
        } else if (pt.group === 'delivery') {
          lx = cx - 12;
          ly = cy + 1;
          anchor = 'end';
        } else if (pt.group === 'unet_narrow') {
          lx = cx - 12;
          ly = cy + 3;
          anchor = 'end';
        } else if (pt.group === 'mamba') {
          lx = cx + 10;
          ly = cy + 3;
          anchor = 'start';
        }

        return (
          <g
            key={pt.short}
            onMouseEnter={() => setHoveredPoint(pt.short)}
            onMouseLeave={() => setHoveredPoint(null)}
            style={{ cursor: 'pointer' }}
          >
            <circle cx={cx} cy={cy} r={isHover ? 7 : 5.5} fill={col} stroke="#FFFFFF" strokeWidth="1.8" />
            <text x={lx} y={ly} textAnchor={anchor} fontSize="10.2" fontWeight="700" fill={col}>
              {pt.short} ({pt.group === 'mamba' ? '≥' : ''}{pt.mfu}%)
            </text>
            <text x={lx} y={ly + 12.5} textAnchor={anchor} fontSize="9" fill="#656E7C" fontFamily="var(--font-mono)">
              {pt.note}
            </text>
          </g>
        );
      })}

      {/* Axes */}
      <line x1={lX0} y1={lY0} x2={lX0} y2={lY0 + lH} stroke="#14181F" strokeWidth="1" />
      <line x1={lX0} y1={lY0 + lH} x2={lX0 + lW} y2={lY0 + lH} stroke="#14181F" strokeWidth="1" />
      <text x={lX0 + lW / 2} y="308" textAnchor="middle" fontSize="10" fill="#475569">
        模型算术强度 Arithmetic Intensity (FLOP / byte)
      </text>
      <text x="16" y={lY0 + lH / 2} textAnchor="middle" fontSize="10" fill="#475569" transform={`rotate(-90 16 ${lY0 + lH / 2})`}>
        实测 TFLOPS
      </text>

      {/* ==================== RIGHT PANEL: 1.28M WALL-CLOCK COMPARISON ==================== */}
      <text x="524" y="24" fontSize="13" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 同 1.28M 预算训练工时（单卡 4090）
      </text>
      <text x="962" y="24" textAnchor="end" fontSize="10.2" fontWeight="700" fill="#0F6B66" fontFamily="var(--font-mono)">
        快 SRFormer / HAT ~25×
      </text>

      {WALLCLOCK_128M.map((row, idx) => {
        const y = rY0 + idx * rowGap;
        const bw = Math.max(4, (row.hours / maxHours) * rW);
        const isHover = hoveredBar === idx;
        const fill = row.highlight
          ? isHover
            ? '#0A524E'
            : '#0F6B66'
          : row.hours > 20
            ? isHover
              ? '#9E241B'
              : '#B83227'
            : isHover
              ? '#64748B'
              : '#94A3B8';
        const insideLabel = row.hours > 25;

        return (
          <g
            key={row.model}
            onMouseEnter={() => setHoveredBar(idx)}
            onMouseLeave={() => setHoveredBar(null)}
            style={{ cursor: 'pointer' }}
          >
            <text
              x={rX0 - 8}
              y={y + 14}
              textAnchor="end"
              fontSize="10"
              fontWeight={row.highlight ? '700' : '500'}
              fill={row.highlight ? '#0F6B66' : '#14181F'}
            >
              {row.model}
            </text>
            <rect x={rX0} y={y + 2} width={rW} height={barH - 4} fill="#F4F2EC" rx="2" />
            <rect x={rX0} y={y + 2} width={bw} height={barH - 4} fill={fill} rx="2" />
            <text
              x={insideLabel ? rX0 + bw - 8 : rX0 + bw + 6}
              y={y + 14}
              textAnchor={insideLabel ? 'end' : 'start'}
              fontSize="10"
              fontWeight="700"
              fill={insideLabel ? '#FFFFFF' : row.highlight ? '#0F6B66' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {row.hours.toFixed(1)}h · {row.imgPerSec} img/s
            </text>
          </g>
        );
      })}

      {/* Bottom infra callout strip */}
      <line x1="524" y1="286" x2="958" y2="286" stroke="#E6E2D8" strokeWidth="1" />
      <text x="524" y="305" fontSize="10" fontWeight="700" fill="#163A70">
        单卡基建护航：31.2 GB 零拷贝 memmap + 线程锁（84 → 258 samples/s, 3.1×）
      </text>
      <text x="524" y="322" fontSize="9.6" fill="#656E7C">
        tiling_gate 烧卡前拦截 2 真 Bug · 40 GB 拐点自动选批 · 8/8 官方基线 2.5 天零报错跑通
      </text>
    </svg>
  );
};
