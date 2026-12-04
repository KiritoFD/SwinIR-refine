import React, { useState } from 'react';
import { MAMBA_MATRIX } from '../../data/slidesData';

export const MambaTopologyChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);

  // Right panel: 6-row Mamba controlled matrix
  const rLabelEnd = 744;
  const rBarX0 = 754;
  const rBarW = 282;
  const rMin = 31.0;
  const rMax = 34.35;
  const xPsnr = (v: number) => rBarX0 + ((v - rMin) / (rMax - rMin)) * rBarW;
  const rStartY = 66;
  const rRowH = 40;

  const rowColor: Record<string, string> = {
    unet: '#0D6E68',
    anchor: '#143A73',
    mamba_hi: '#B45309',
    mamba: '#DC2626',
    mamba_worst: '#991B1B',
  };

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="Mamba Out 三体蚂蚁爬墓碑二维拓扑错配与8组受控实测矩阵图"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="518" y1="18" x2="518" y2="402" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: 2D CONV VS 1D ANT ON TOMBSTONE ==================== */}
      <text x="18" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 2D 局部邻域 vs 1D 光栅展开（蚂蚁爬墓碑）
      </text>

      {/* Top box: 2D Conv 3x3 direct adjacency */}
      <rect x="18" y="54" width="482" height="148" fill="#F0FDFA" stroke="#0D6E68" strokeWidth="1.6" rx="8" />
      <text x="34" y="80" fontSize="14.5" fontWeight="800" fill="#0D6E68">
        2D 卷积（3×3）：物理近邻 P / Q 单步直连
      </text>

      {/* 4x3 Grid showing P and Q adjacent vertically */}
      {[0, 1, 2].map((r) =>
        [0, 1, 2, 3].map((c) => {
          const x = 44 + c * 42;
          const y = 96 + r * 30;
          const isP = r === 0 && c === 1;
          const isQ = r === 1 && c === 1;
          const inKernel = c <= 2;
          return (
            <g key={`g-${r}-${c}`}>
              <rect
                x={x}
                y={y}
                width="36"
                height="24"
                rx="4"
                fill={isP ? '#143A73' : isQ ? '#0D6E68' : inKernel ? '#CCFBF1' : '#FFFFFF'}
                stroke={isP || isQ ? '#0F172A' : '#0D6E68'}
                strokeWidth={isP || isQ ? '1.8' : '1'}
              />
              {isP && (
                <text x={x + 18} y={y + 16.5} textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#FFFFFF" fontFamily="var(--font-mono)">
                  P
                </text>
              )}
              {isQ && (
                <text x={x + 18} y={y + 16.5} textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#FFFFFF" fontFamily="var(--font-mono)">
                  Q
                </text>
              )}
            </g>
          );
        }),
      )}

      {/* Right explanation inside Top box */}
      <text x="234" y="116" fontSize="14" fontWeight="700" fill="#0F172A">
        距离 d(P, Q) = 1 像素
      </text>
      <text x="234" y="140" fontSize="13" fill="#334155">
        • 一次 3×3 卷积即刻聚合四邻域
      </text>
      <text x="234" y="162" fontSize="13" fill="#334155">
        • 严格保持二维边缘相位与 PSF 对称
      </text>
      <text x="234" y="184" fontSize="13" fontWeight="700" fill="#0D6E68">
        • 原生映射 Tensor Core 高效 GEMM
      </text>

      {/* Bottom box: 1D Raster Scan */}
      <rect x="18" y="218" width="482" height="178" fill="#FEF2F2" stroke="#C42B22" strokeWidth="1.6" rx="8" />
      <text x="34" y="244" fontSize="14.5" fontWeight="800" fill="#C42B22">
        1D Mamba 光栅扫描：蚂蚁爬墓碑，近邻被拉隔整行 W
      </text>

      {/* 1D flattened token strip */}
      {[
        { label: '...', x: 34, w: 34, fill: '#FFFFFF', text: '#64748B' },
        { label: 'P', x: 74, w: 38, fill: '#143A73', text: '#FFFFFF' },
        { label: '行内 W−1 个像素（状态递归衰减）', x: 118, w: 256, fill: '#FEE2E2', text: '#991B1B' },
        { label: 'Q', x: 380, w: 38, fill: '#0D6E68', text: '#FFFFFF' },
        { label: '...', x: 424, w: 58, fill: '#FFFFFF', text: '#64748B' },
      ].map((tok, i) => (
        <g key={i}>
          <rect
            x={tok.x}
            y="264"
            width={tok.w}
            height="34"
            rx="4"
            fill={tok.fill}
            stroke={tok.label === 'P' || tok.label === 'Q' ? '#0F172A' : '#DC2626'}
            strokeWidth="1.4"
          />
          <text x={tok.x + tok.w / 2} y="286" textAnchor="middle" fontSize="13" fontWeight="700" fill={tok.text}>
            {tok.label}
          </text>
        </g>
      ))}

      {/* Arc connecting P to Q */}
      <path d="M 93 302 C 160 332, 330 332, 399 302" fill="none" stroke="#C42B22" strokeWidth="2.2" strokeDasharray="5 3" />
      <text x="246" y="338" textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#C42B22">
        步长跳变：Δ = W（全分辨图 W = 128 ~ 512）
      </text>

      <text x="34" y="364" fontSize="13" fill="#334155">
        • 隐状态在长程扫描中反复覆写，多向扫描倍增显存带宽压力
      </text>
      <text x="34" y="384" fontSize="13" fontWeight="700" fill="#991B1B">
        • 硬件墙：官核 MFU ≥3.6% · 全分 ~30 s/步 · 50.3 GB OOM
      </text>

      {/* ==================== RIGHT: 6-ROW CONTROLLED MAMBA MATRIX ==================== */}
      <text x="542" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 视觉 Mamba 8 组受控矩阵（A-strict PSNR-Y）
      </text>

      {/* Bicubic 31.73 dashed line */}
      <line
        x1={xPsnr(31.73)}
        y1={rStartY - 12}
        x2={xPsnr(31.73)}
        y2={rStartY + MAMBA_MATRIX.length * rRowH + 2}
        stroke="#64748B"
        strokeWidth="1.5"
        strokeDasharray="4 3"
      />
      <text x={xPsnr(31.73) + 6} y={rStartY - 14} fontSize="12.5" fontWeight="700" fill="#475569">
        Bicubic 31.73
      </text>

      {MAMBA_MATRIX.map((row, idx) => {
        const y = rStartY + idx * rRowH;
        const w = Math.max(10, xPsnr(row.psnr) - rBarX0);
        const col = rowColor[row.kind];
        const active = hoveredRow === idx;
        const isHighlight = row.kind === 'unet' || row.kind === 'mamba_worst';

        return (
          <g
            key={row.name}
            onMouseEnter={() => setHoveredRow(idx)}
            onMouseLeave={() => setHoveredRow(null)}
            style={{ cursor: 'pointer' }}
          >
            {(isHighlight || active) && (
              <rect
                x="536"
                y={y - 3}
                width="572"
                height="34"
                fill={row.kind === 'unet' ? '#F0FDFA' : row.kind === 'mamba_worst' ? '#FEF2F2' : '#F8FAFC'}
                rx="4"
              />
            )}
            <text
              x={rLabelEnd}
              y={y + 19}
              textAnchor="end"
              fontSize="13.2"
              fontWeight={isHighlight || row.kind === 'anchor' ? '700' : '600'}
              fill={row.kind === 'unet' ? '#0D6E68' : row.kind === 'anchor' ? '#143A73' : '#1E293B'}
            >
              {row.name}
            </text>
            <rect x={rBarX0} y={y + 5} width={w} height="18" fill={col} rx="3" />
            <text
              x={rBarX0 + w + 8}
              y={y + 19}
              fontSize="13.8"
              fontWeight="800"
              fill={col}
              fontFamily="var(--font-mono)"
            >
              {row.psnr.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Bottom quantitative verdict box */}
      <rect x="542" y="320" width="560" height="78" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.4" rx="6" />
      <text x="560" y="346" fontSize="14.5" fontWeight="800" fill="#991B1B">
        等 328k 样本落后 U-Net −2.28 dB（31.68 vs 33.97，反输 Bicubic）
      </text>
      <text x="560" y="369" fontSize="13.2" fontWeight="700" fill="#1E293B">
        喂至 4.7× 样本（1.54M）仅 33.42 dB，仍输 0.59M 浅层卷积 VDSR（33.68）
      </text>
      <text x="560" y="390" fontSize="12.5" fill="#64748B">
        10.3 h 视觉 Mamba 矩阵探索，最终全面不敌 1.6 h Haar 单臂
      </text>
    </svg>
  );
};
