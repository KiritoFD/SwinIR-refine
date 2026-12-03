import React, { useState } from 'react';
import { NEGATIVE_ROUTES } from '../../data/slidesData';

export const MambaAntChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);

  // Right chart: Negative Routes Horizontal Bars
  const rX0 = 568;
  const rY0 = 44;
  const rW = 310;
  const minP = 25.0;
  const maxP = 35.2;
  const xP = (v: number) => rX0 + ((v - minP) / (maxP - minP)) * rW;
  const rowStep = 24;

  // Left: 2D Grid vs 1D Raster Scan (Three-Body Ant on Tombstone)
  const cellSize = 26;
  const g1X = 36;
  const g1Y = 64;
  const g2X = 220;
  const g2Y = 64;

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="三体蚂蚁爬墓碑一维扫描拓扑代价与 Mamba 及负面路线定量落差图"
    >
      <defs>
        <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#B83227" />
        </marker>
      </defs>

      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />
      <line x1="398" y1="20" x2="398" y2="322" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: THREE-BODY ANT TOPOLOGY ==================== */}
      <text x="20" y="23" fontSize="13.2" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. 《三体Ⅱ》蚂蚁爬墓碑：2D 邻域 vs 1D 光栅展开
      </text>

      {/* Sub-panel A1: 2D Conv */}
      <text x={g1X + 65} y="50" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0F6B66">
        2D 卷积：一眼看清二维字形
      </text>
      {[0, 1, 2, 3, 4].map((r) =>
        [0, 1, 2, 3, 4].map((c) => {
          const isCenter = r === 2 && c === 2;
          const isNeighbor = Math.abs(r - 2) <= 1 && Math.abs(c - 2) <= 1;
          const fill = isCenter ? '#0F6B66' : isNeighbor ? '#D6ECE9' : '#F8F7F4';
          return (
            <rect
              key={`c-${r}-${c}`}
              x={g1X + c * cellSize}
              y={g1Y + r * cellSize}
              width={cellSize - 2}
              height={cellSize - 2}
              fill={fill}
              stroke={isNeighbor ? '#0F6B66' : '#DDD9CE'}
              strokeWidth={isNeighbor ? 1.2 : 0.8}
              rx="1.5"
            />
          );
        })
      )}
      <text x={g1X + 2 * cellSize + 12} y={g1Y + 2 * cellSize + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">P</text>
      <text x={g1X + 2 * cellSize + 12} y={g1Y + 3 * cellSize + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0F6B66" fontFamily="var(--font-mono)">Q</text>
      <text x={g1X + 65} y="210" textAnchor="middle" fontSize="9.6" fill="#0F6B66" fontWeight="600">
        P 与 Q 物理距离 = 1 px
      </text>
      <text x={g1X + 65} y="224" textAnchor="middle" fontSize="9.2" fill="#656E7C">
        3×3 卷积天然同步聚合八邻域
      </text>

      {/* Sub-panel A2: 1D Raster Scan (Ant Path) */}
      <text x={g2X + 65} y="50" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#B83227">
        1D 扫描：蚂蚁沿刻痕单线爬行
      </text>
      {[0, 1, 2, 3, 4].map((r) =>
        [0, 1, 2, 3, 4].map((c) => {
          const isP = r === 2 && c === 2;
          const isQ = r === 3 && c === 2;
          const onAntPath = (r === 2 && c >= 2) || (r === 3 && c <= 2);
          const fill = isP || isQ ? '#B83227' : onAntPath ? '#FCE8E6' : '#F8F7F4';
          return (
            <rect
              key={`m-${r}-${c}`}
              x={g2X + c * cellSize}
              y={g2Y + r * cellSize}
              width={cellSize - 2}
              height={cellSize - 2}
              fill={fill}
              stroke={isP || isQ ? '#B83227' : onAntPath ? '#DC8A83' : '#DDD9CE'}
              strokeWidth={isP || isQ ? 1.4 : 0.8}
              rx="1.5"
            />
          );
        })
      )}
      {/* Raster detour path from P(2,2) -> end of row 2 -> wrap -> start of row 3 -> Q(3,2) */}
      <path
        d={`M ${g2X + 2 * cellSize + 19} ${g2Y + 2 * cellSize + 12}
            L ${g2X + 4 * cellSize + 20} ${g2Y + 2 * cellSize + 12}
            C ${g2X + 5 * cellSize + 14} ${g2Y + 2 * cellSize + 12},
              ${g2X + 5 * cellSize + 14} ${g2Y + 3 * cellSize - 2},
              ${g2X + 4 * cellSize + 16} ${g2Y + 3 * cellSize - 2}
            L ${g2X - 4} ${g2Y + 3 * cellSize - 2}
            C ${g2X - 14} ${g2Y + 3 * cellSize - 2},
              ${g2X - 14} ${g2Y + 3 * cellSize + 12},
              ${g2X + 4} ${g2Y + 3 * cellSize + 12}
            L ${g2X + 2 * cellSize - 2} ${g2Y + 3 * cellSize + 12}`}
        fill="none"
        stroke="#B83227"
        strokeWidth="1.6"
        strokeDasharray="3 2"
        markerEnd="url(#arrRed)"
      />
      <text x={g2X + 2 * cellSize + 12} y={g2Y + 2 * cellSize + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">P</text>
      <text x={g2X + 2 * cellSize + 12} y={g2Y + 3 * cellSize + 16} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">Q</text>

      <text x={g2X + 65} y="210" textAnchor="middle" fontSize="9.6" fill="#B83227" fontWeight="700">
        序列距离被拉长至一整行 W
      </text>
      <text x={g2X + 65} y="224" textAnchor="middle" fontSize="9.2" fill="#656E7C">
        多向扫描叠高隐状态与显存流量
      </text>

      {/* Bottom 1D unfolded sequence bar */}
      <line x1="20" y1="242" x2="378" y2="242" stroke="#E6E2D8" strokeWidth="1" />
      <text x="20" y="259" fontSize="10.2" fontWeight="700" fill="#14181F">
        硬件与时间成本双账本（单卡 RTX 4090）
      </text>

      <text x="20" y="279" fontSize="9.6" fill="#334155">
        • 官核 MFU 下界：<tspan fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">≥ 3.6%</tspan>（状态访存难走 Tensor Core）
      </text>
      <text x="20" y="297" fontSize="9.6" fill="#334155">
        • 全分辨率配置：<tspan fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">~30 s/步</tspan> · 纯 PyTorch 回退 <tspan fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">50.3 GB OOM</tspan>
      </text>
      <text x="20" y="315" fontSize="9.6" fill="#163A70" fontWeight="700">
        • ROI 终判：10.3h 探索总投入（8 臂） &lt; 单臂 1.6h Haar 方案
      </text>

      {/* ==================== RIGHT PANEL: NEGATIVE ROUTES QUANTITATIVE GAP ==================== */}
      <text x="416" y="23" fontSize="13.2" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 负面路线定量落差（RealSR V3 ×2 · PSNR-Y dB）
      </text>

      {/* Reference dashed lines: Bicubic 31.73 & WaveSR 34.46 */}
      <line x1={xP(31.73)} y1={rY0 - 4} x2={xP(31.73)} y2={rY0 + NEGATIVE_ROUTES.length * rowStep} stroke="#64748B" strokeWidth="1.1" strokeDasharray="3 3" />
      <text x={xP(31.73) - 3} y={rY0 - 7} textAnchor="end" fontSize="8.8" fill="#64748B" fontFamily="var(--font-mono)">
        Bicubic 31.73
      </text>

      <line x1={xP(34.46)} y1={rY0 - 4} x2={xP(34.46)} y2={rY0 + NEGATIVE_ROUTES.length * rowStep} stroke="#0F6B66" strokeWidth="1.2" strokeDasharray="5 3" />
      <text x={xP(34.46) + 3} y={rY0 - 7} textAnchor="start" fontSize="8.8" fontWeight="700" fill="#0F6B66" fontFamily="var(--font-mono)">
        WaveSR 34.46
      </text>

      {NEGATIVE_ROUTES.map((row, i) => {
        const y = rY0 + i * rowStep;
        const bw = Math.max(8, xP(row.psnr) - rX0);
        const isHover = hoveredRow === i;
        const fill =
          row.kind === 'ref'
            ? '#0F6B66'
            : row.kind === 'anchor'
              ? '#163A70'
              : row.kind === 'mamba'
                ? '#B83227'
                : row.kind === 'split'
                  ? '#475569'
                  : '#D47B5A';

        return (
          <g
            key={row.name}
            onMouseEnter={() => setHoveredRow(i)}
            onMouseLeave={() => setHoveredRow(null)}
            style={{ cursor: 'pointer' }}
          >
            {isHover && <rect x="412" y={y - 1} width="554" height={rowStep - 1} fill="#F4F2EC" rx="2" />}
            <text
              x={rX0 - 7}
              y={y + 13}
              textAnchor="end"
              fontSize="9.6"
              fontWeight={row.kind === 'ref' || row.kind === 'anchor' || row.kind === 'mamba' ? '700' : '500'}
              fill={row.kind === 'ref' ? '#0F6B66' : row.kind === 'anchor' ? '#163A70' : row.kind === 'mamba' ? '#B83227' : '#334155'}
            >
              {row.name}
            </text>
            <rect x={rX0} y={y + 3} width={bw} height="13.5" fill={fill} rx="1.5" />
            <text
              x={rX0 + bw + 5}
              y={y + 13}
              fontSize="9.4"
              fontWeight="700"
              fill={row.kind === 'ref' ? '#0F6B66' : row.kind === 'mamba' ? '#B83227' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {row.psnr.toFixed(2)}{row.delta !== 0 ? ` (${row.delta.toFixed(2)})` : ''}
            </text>
          </g>
        );
      })}

      <text x="416" y="328" fontSize="9.2" fill="#656E7C">
        严谨边界：否定本次 390 对小样本单卡配置（非证明 SSM 在大视觉预训练上普遍无效）；Mamba 并行扫描未误述为逐步串行。
      </text>
    </svg>
  );
};
