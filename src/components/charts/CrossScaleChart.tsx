import React, { useState } from 'react';
import { CROSS_SCALE_BOUNDS } from '../../data/slidesData';

const BOUNDARIES = [
  {
    code: '01',
    title: '参考带 ≠ 数学硬天花板',
    line1: '34.4–35.7 dB 由均值位移模型导出；',
    line2: '可变形对齐或外部先验仍具突破空间。',
  },
  {
    code: '02',
    title: '87 / 100 胜率严格归属无投影版',
    line1: 'Wilcoxon p = 1.31×10⁻¹⁴ 来自无投影 WaveSR（34.41）；',
    line2: 'WD-DCP 在此基础上推进至 34.46 dB。',
  },
  {
    code: '03',
    title: 'WD-DCP (34.46) 单列为低频扩展',
    line1: 'η = 0.12 在 [0.05, 0.20] 区间保持平坦稳定，',
    line2: '正式主结果仍以无投影 34.41 dB 为准。',
  },
  {
    code: '04',
    title: '负面结论限定小样本单卡条件',
    line1: 'Mamba 与流匹配结论基于 390 对实拍与单卡 4090，',
    line2: '不否定百万级数据集或多卡算力下的可能表现。',
  },
];

export const CrossScaleChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);

  // Left: Cross-scale dumbbell
  const lX0 = 114;
  const lW = 428;
  const minVal = 28.5;
  const maxVal = 41.2;
  const xPos = (v: number) => lX0 + ((v - minVal) / (maxVal - minVal)) * lW;
  const rowYs = [126, 218, 310];

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="RealSR跨尺度误差参考带对照与四条审慎证据边界"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="590" y1="18" x2="590" y2="402" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: CROSS-SCALE DUMBBELL ==================== */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 跨尺度误差参考带 vs WaveSR 实测（PSNR-Y, dB）
      </text>

      {/* Inline Legend */}
      <circle cx="28" cy="60" r="6" fill="#0D6E68" />
      <text x="42" y="65" fontSize="13.2" fontWeight="700" fill="#0D6E68">
        WaveSR 实测
      </text>
      <rect x="158" y="54" width="12" height="12" fill="#B45309" rx="2" />
      <text x="178" y="65" fontSize="13.2" fontWeight="700" fill="#B45309">
        +0.3 px 参考值
      </text>
      <circle cx="318" cy="60" r="6" fill="#FFFFFF" stroke="#64748B" strokeWidth="2.2" />
      <text x="332" y="65" fontSize="13.2" fontWeight="600" fill="#475569">
        带宽+噪底参考
      </text>

      {/* Grid ticks */}
      {[30, 32, 34, 36, 38, 40].map((tick) => {
        const x = xPos(tick);
        return (
          <g key={tick}>
            <line x1={x} y1="86" x2={x} y2="348" stroke="#E2E8F0" strokeWidth="1" />
            <text x={x} y="368" textAnchor="middle" fontSize="13" fill="#475569" fontFamily="var(--font-mono)">
              {tick}
            </text>
          </g>
        );
      })}

      {CROSS_SCALE_BOUNDS.map((row, idx) => {
        const y = rowYs[idx];
        const xOurs = xPos(row.ours);
        const x03 = xPos(row.ref03px);
        const xBand = xPos(row.bandNoise);
        const active = hoveredRow === idx;

        return (
          <g
            key={row.scale}
            onMouseEnter={() => setHoveredRow(idx)}
            onMouseLeave={() => setHoveredRow(null)}
            style={{ cursor: 'pointer' }}
          >
            {active && <rect x="16" y={y - 38} width="554" height="76" fill="#F8FAFC" rx="6" />}

            {/* Scale name & best lambda */}
            <text x="104" y={y - 2} textAnchor="end" fontSize="14.5" fontWeight="800" fill="#0F172A">
              {row.scale}
            </text>
            <text x="104" y={y + 18} textAnchor="end" fontSize="13" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
              最佳 {row.bestLambda}
            </text>

            {/* Range track from ours/ref to band+noise */}
            <line x1={Math.min(xOurs, x03)} y1={y} x2={xBand} y2={y} stroke="#CBD5E1" strokeWidth="4" strokeLinecap="round" />

            {/* Empirical band highlight for x2 */}
            {row.ref04px !== null && (
              <rect x={xPos(row.ref04px)} y={y - 9} width={x03 - xPos(row.ref04px)} height="18" fill="#FEF3C7" stroke="#D97706" strokeWidth="1.2" rx="3" />
            )}

            {/* Headroom callout for x3 */}
            {idx === 1 && (
              <line x1={xOurs} y1={y} x2={x03} y2={y} stroke="#C42B22" strokeWidth="4.5" />
            )}

            {/* Band+noise circle */}
            <circle cx={xBand} cy={y} r="6.5" fill="#FFFFFF" stroke="#64748B" strokeWidth="2.2" />
            <text x={xBand} y={y - 14} textAnchor="middle" fontSize="12.5" fontWeight="600" fill="#475569" fontFamily="var(--font-mono)">
              {row.bandNoise.toFixed(1)}
            </text>

            {/* +0.3 px reference square */}
            <rect x={x03 - 6} y={y - 6} width="12" height="12" fill="#B45309" stroke="#FFFFFF" strokeWidth="1.8" rx="2" />
            {idx === 0 && (
              <text x={x03 + 4} y={y + 24} textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#B45309" fontFamily="var(--font-mono)">
                35.7
              </text>
            )}
            {idx === 1 && (
              <text x={x03 + 6} y={y - 14} textAnchor="start" fontSize="12.5" fontWeight="700" fill="#B45309" fontFamily="var(--font-mono)">
                32.0
              </text>
            )}

            {/* WaveSR ours dot */}
            <circle cx={xOurs} cy={y} r={active ? 8.5 : 7} fill="#0D6E68" stroke="#FFFFFF" strokeWidth="2.2" />
            {idx === 0 && (
              <text x={xOurs - 4} y={y - 15} textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#0D6E68" fontFamily="var(--font-mono)">
                34.41
              </text>
            )}
            {idx === 1 && (
              <text x={xOurs - 2} y={y + 24} textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#0D6E68" fontFamily="var(--font-mono)">
                31.13
              </text>
            )}
            {idx === 2 && (
              <text x={xOurs} y={y + 24} textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#0D6E68" fontFamily="var(--font-mono)">
                29.51
              </text>
            )}

            {/* Status text cleanly placed in guaranteed open whitespace */}
            {idx === 0 && (
              <text x="566" y={y + 24} textAnchor="end" fontSize="12.2" fontWeight="600" fill="#475569">
                稳落 34.4–35.7 参考带
              </text>
            )}
            {idx === 1 && (
              <text x="566" y={y + 5} textAnchor="end" fontSize="12.8" fontWeight="700" fill="#C42B22">
                ← 距 32.0 留白 0.87 dB 优化余量
              </text>
            )}
            {idx === 2 && (
              <text x="566" y={y + 5} textAnchor="end" fontSize="12.5" fontWeight="600" fill="#475569">
                ← 紧贴 +0.3 px 参考值 (29.5 dB)
              </text>
            )}
          </g>
        );
      })}

      {/* Bottom lambda drift takeaway */}
      <text x="20" y="404" fontSize="13.2" fontWeight="700" fill="#143A73">
        关键发现：最佳高频权重 λ 在 ×2 / ×3 / ×4 间呈 8 → 2 → 5 随尺度非单调变化
      </text>

      {/* ==================== RIGHT: FOUR EVIDENCE BOUNDARIES (PURE SVG TEXT) ==================== */}
      <text x="614" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 四条绝不越界的审慎证据红线
      </text>

      {BOUNDARIES.map((b, i) => {
        const y = 58 + i * 86;
        return (
          <g key={b.code}>
            <rect x="614" y={y} width="486" height="74" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.3" rx="6" />
            <rect x="626" y={y + 12} width="32" height="24" fill="#143A73" rx="4" />
            <text x="642" y={y + 29} textAnchor="middle" fontSize="13" fontWeight="800" fill="#FFFFFF" fontFamily="var(--font-mono)">
              {b.code}
            </text>
            <text x="668" y={y + 29} fontSize="14.5" fontWeight="800" fill="#0F172A">
              {b.title}
            </text>
            <text x="626" y={y + 50} fontSize="12.8" fill="#334155">
              {b.line1}
            </text>
            <text x="626" y={y + 66} fontSize="12.8" fill="#334155">
              {b.line2}
            </text>
          </g>
        );
      })}
    </svg>
  );
};
