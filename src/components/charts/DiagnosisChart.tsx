import React, { useState } from 'react';
import { SHIFT_SENSITIVITY, SPECTRAL_OCTAVES } from '../../data/slidesData';

export const DiagnosisChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredOctave, setHoveredOctave] = useState<number | null>(null);
  const [hoveredShift, setHoveredShift] = useState<number | null>(null);

  // Left chart geometry (Radial Spectral Power Ratio)
  const lX0 = 56;
  const lY0 = 48;
  const lW = 384;
  const lH = 228;
  const maxY = 1.25;
  const yScaleL = (v: number) => lY0 + lH - (v / maxY) * lH;

  // Right chart geometry (Subpixel Shift Sensitivity)
  const rX0 = 540;
  const rY0 = 48;
  const rW = 410;
  const rH = 228;
  const xMinR = 0.14;
  const xMaxR = 1.06;
  const yMinR = 25.5;
  const yMaxR = 43.0;
  const xScaleR = (px: number) => rX0 + ((px - xMinR) / (xMaxR - xMinR)) * rW;
  const yScaleR = (db: number) => rY0 + rH - ((db - yMinR) / (yMaxR - yMinR)) * rH;

  const polylinePts = SHIFT_SENSITIVITY.map((d) => `${xScaleR(d.px)},${yScaleR(d.psnr)}`).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="径向频谱缺口与亚像素配准错位敏感度双联诊断图"
    >
      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />

      {/* Center subtle hairline divider */}
      <line x1="484" y1="22" x2="484" y2="318" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: SPECTRAL OCTAVE ==================== */}
      <text x="20" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. 径向功率谱比（重建 / 真值）
      </text>
      <text x="440" y="24" textAnchor="end" fontSize="11" fill="#656E7C" fontFamily="var(--font-mono)">
        a* = 0.86 &lt; 1（细节缺失 ≠ 欠锐化）
      </text>

      {/* Horizontal gridlines */}
      {[0, 0.25, 0.5, 0.75, 1.0, 1.2].map((tick) => {
        const y = yScaleL(tick);
        const isRef = tick === 1.0;
        return (
          <g key={tick}>
            <line
              x1={lX0}
              y1={y}
              x2={lX0 + lW}
              y2={y}
              stroke={isRef ? '#163A70' : '#ECE9E1'}
              strokeWidth={isRef ? 1.2 : 0.8}
              strokeDasharray={isRef ? '4 3' : undefined}
            />
            <text
              x={lX0 - 8}
              y={y + 4}
              textAnchor="end"
              fontSize="10.5"
              fill={isRef ? '#163A70' : '#7B8492'}
              fontWeight={isRef ? '600' : '400'}
              fontFamily="var(--font-mono)"
            >
              {tick.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Ideal 1.0 label */}
      <text x={lX0 + lW - 2} y={yScaleL(1.0) - 6} textAnchor="end" fontSize="9.8" fill="#163A70" fontWeight="600">
        真值基准 1.00
      </text>

      {/* Bars */}
      {SPECTRAL_OCTAVES.map((item, i) => {
        const slotW = lW / SPECTRAL_OCTAVES.length;
        const barW = 46;
        const bx = lX0 + i * slotW + (slotW - barW) / 2;
        const by = yScaleL(item.ratio);
        const bh = lY0 + lH - by;
        const isHovered = hoveredOctave === i;
        const fill =
          item.status === 'gap'
            ? isHovered
              ? '#9E241B'
              : '#B83227'
            : item.status === 'mid'
              ? isHovered
                ? '#B46916'
                : '#C97B24'
              : isHovered
                ? '#0F2C59'
                : '#1F4B85';

        return (
          <g
            key={item.band}
            onMouseEnter={() => setHoveredOctave(i)}
            onMouseLeave={() => setHoveredOctave(null)}
            style={{ cursor: 'pointer' }}
          >
            <rect x={bx} y={by} width={barW} height={bh} fill={fill} rx="2" />
            <text
              x={bx + barW / 2}
              y={by - 7}
              textAnchor="middle"
              fontSize="11.5"
              fontWeight="700"
              fill={item.status === 'gap' ? '#B83227' : '#14181F'}
              fontFamily="var(--font-mono)"
            >
              {item.ratio.toFixed(3)}
            </text>
            <text
              x={bx + barW / 2}
              y={lY0 + lH + 17}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight={item.status === 'gap' ? '700' : '500'}
              fill={item.status === 'gap' ? '#B83227' : '#475569'}
              fontFamily="var(--font-mono)"
            >
              {item.band}
            </text>
            {item.status === 'gap' && (
              <text
                x={bx + barW / 2}
                y={lY0 + lH + 31}
                textAnchor="middle"
                fontSize="9.8"
                fontWeight="700"
                fill="#B83227"
              >
                最高倍频程缺口
              </text>
            )}
          </g>
        );
      })}

      {/* Bottom baseline & subtle regional breakdown */}
      <line x1={lX0} y1={lY0 + lH} x2={lX0 + lW} y2={lY0 + lH} stroke="#14181F" strokeWidth="1" />
      <text x={lX0} y="326" fontSize="10" fill="#656E7C">
        分区域高频能量比：平坦区 0.212（噪控正常） · 边缘区 0.626 · 纹理区 0.500（r = +0.608）
      </text>

      {/* ==================== RIGHT PANEL: SUBPIXEL SHIFT ==================== */}
      <text x="510" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 亚像素配准位移敏感度与 ×2 参考带
      </text>
      <text x="950" y="24" textAnchor="end" fontSize="11" fill="#0F6B66" fontFamily="var(--font-mono)">
        MAD 噪底 49.05 dB（远在画外）
      </text>

      {/* Y gridlines */}
      {[27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5].map((db) => {
        const y = yScaleR(db);
        return (
          <g key={db}>
            <line x1={rX0} y1={y} x2={rX0 + rW} y2={y} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={rX0 - 8} y={y + 4} textAnchor="end" fontSize="10.2" fill="#7B8492" fontFamily="var(--font-mono)">
              {db.toFixed(1)}
            </text>
          </g>
        );
      })}

      {/* Empirical Reference Band (34.4 - 35.7 dB) */}
      <rect
        x={rX0}
        y={yScaleR(35.7)}
        width={rW}
        height={yScaleR(34.4) - yScaleR(35.7)}
        fill="#D4A24C"
        fillOpacity="0.18"
      />
      <text x={rX0 + rW - 4} y={yScaleR(35.7) - 5} textAnchor="end" fontSize="10" fontWeight="600" fill="#926313">
        ×2 经验参考带 34.4–35.7 dB（0.3–0.4 px 模拟）
      </text>

      {/* Vertical Real Patchwise Misalignment Band (0.3 - 0.5 px) */}
      <rect
        x={xScaleR(0.3)}
        y={rY0}
        width={xScaleR(0.5) - xScaleR(0.3)}
        height={rH}
        fill="#B83227"
        fillOpacity="0.065"
      />
      <line x1={xScaleR(0.476)} y1={rY0} x2={xScaleR(0.476)} y2={rY0 + rH} stroke="#B83227" strokeWidth="1" strokeDasharray="3 3" />
      <text x={xScaleR(0.48)} y={rY0 + rH - 12} fontSize="9.8" fontWeight="600" fill="#B83227">
        8×8 网格实测 0.476 px (27.3× 噪底)
      </text>

      {/* WaveSR actual dashed line (34.46 dB) */}
      <line
        x1={rX0}
        y1={yScaleR(34.46)}
        x2={rX0 + rW}
        y2={yScaleR(34.46)}
        stroke="#0F6B66"
        strokeWidth="1.5"
        strokeDasharray="6 3"
      />
      <text x={rX0 + rW - 4} y={yScaleR(34.46) + 13} textAnchor="end" fontSize="10.2" fontWeight="700" fill="#0F6B66" fontFamily="var(--font-mono)">
        WaveSR 实测 34.46 dB
      </text>

      {/* Sensitivity curve */}
      <polyline points={polylinePts} fill="none" stroke="#163A70" strokeWidth="2.4" strokeLinejoin="round" />

      {/* Points */}
      {SHIFT_SENSITIVITY.map((pt, i) => {
        const cx = xScaleR(pt.px);
        const cy = yScaleR(pt.psnr);
        const active = hoveredShift === i;
        const labelDx = pt.px === 1.0 ? -4 : pt.px === 0.5 ? 2 : 10;
        const labelDy = pt.px === 0.5 ? 20 : pt.px === 1.0 ? -12 : -10;
        const anchor = pt.px === 1.0 ? 'end' : 'start';
        return (
          <g
            key={pt.px}
            onMouseEnter={() => setHoveredShift(i)}
            onMouseLeave={() => setHoveredShift(null)}
            style={{ cursor: 'pointer' }}
          >
            <circle cx={cx} cy={cy} r={active ? 6.5 : 4.8} fill="#FFFFFF" stroke="#163A70" strokeWidth="2.4" />
            <text
              x={cx + labelDx}
              y={cy + labelDy}
              textAnchor={anchor}
              fontSize="11"
              fontWeight="700"
              fill="#163A70"
              fontFamily="var(--font-mono)"
            >
              {pt.psnr.toFixed(2)} dB
            </text>
          </g>
        );
      })}

      {/* X axis ticks */}
      {[0.2, 0.4, 0.6, 0.8, 1.0].map((px) => {
        const x = xScaleR(px);
        return (
          <g key={px}>
            <line x1={x} y1={rY0 + rH} x2={x} y2={rY0 + rH + 4} stroke="#14181F" strokeWidth="1" />
            <text x={x} y={rY0 + rH + 17} textAnchor="middle" fontSize="10.2" fill="#475569" fontFamily="var(--font-mono)">
              {px.toFixed(1)} px
            </text>
          </g>
        );
      })}

      <line x1={rX0} y1={rY0 + rH} x2={rX0 + rW} y2={rY0 + rH} stroke="#14181F" strokeWidth="1" />
      <text x={rX0 + rW / 2} y="326" textAnchor="middle" fontSize="10" fill="#656E7C">
        亚像素傅里叶相移残差（带宽+噪声理想基准 40.1 dB · 错位为主导约束）
      </text>
    </svg>
  );
};
