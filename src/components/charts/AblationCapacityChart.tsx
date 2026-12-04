import React, { useState } from 'react';
import { CAPACITY_MFU_CURVE, TRACEABLE_ABLATIONS } from '../../data/slidesData';

export const AblationCapacityChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredAbl, setHoveredAbl] = useState<number | null>(null);
  const [hoveredCap, setHoveredCap] = useState<number | null>(null);

  // Left: 8 single-factor ablations
  const lLabelEnd = 248;
  const lBarX0 = 260;
  const lBarW = 248;
  const lStartY = 66;
  const lRowH = 38;
  const xDelta = (d: number) => (d / 0.62) * lBarW;

  const catColor: Record<string, string> = {
    arch: '#143A73',
    opt: '#0D6E68',
    freq: '#0F766E',
    infer: '#2563EB',
    pre: '#475569',
    cap: '#C42B22',
  };

  // Right: Capacity saturation (PSNR left axis vs 4090 MFU right axis)
  const rX0 = 668;
  const rY0 = 76;
  const rW = 376;
  const rH = 236;
  const xIdx = (i: number) => rX0 + 24 + (i / (CAPACITY_MFU_CURVE.length - 1)) * (rW - 48);
  const yPsnr = (v: number) => rY0 + rH - ((v - 33.65) / (34.25 - 33.65)) * rH;
  const yMfu = (v: number) => rY0 + rH - (v / 40) * rH;

  const psnrPts = CAPACITY_MFU_CURVE.map((d, i) => `${xIdx(i)},${yPsnr(d.psnr)}`).join(' ');
  const mfuPts = CAPACITY_MFU_CURVE.map((d, i) => `${xIdx(i)},${yMfu(d.mfu)}`).join(' ');
  const yDit = yPsnr(33.76);

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="严格单一控制组可溯源消融阶梯与通道扩容精度饱和对比4090 MFU双轴图"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="590" y1="18" x2="590" y2="402" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: SINGLE-FACTOR ABLATIONS ==================== */}
      <text x="18" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 单因子可溯源消融收益（dB，严禁跨基线硬加）
      </text>

      {TRACEABLE_ABLATIONS.map((item, idx) => {
        const y = lStartY + idx * lRowH;
        const w = Math.max(8, xDelta(item.delta));
        const active = hoveredAbl === idx;
        const isHero = idx === 0;
        const isCap = item.category === 'cap';
        const col = catColor[item.category];

        return (
          <g
            key={item.label}
            onMouseEnter={() => setHoveredAbl(idx)}
            onMouseLeave={() => setHoveredAbl(null)}
            style={{ cursor: 'pointer' }}
          >
            {(isHero || isCap || active) && (
              <rect
                x="14"
                y={y - 3}
                width="564"
                height="32"
                fill={isHero ? '#EFF6FF' : isCap ? '#FEF2F2' : '#F8FAFC'}
                rx="4"
              />
            )}
            <text
              x={lLabelEnd}
              y={y + 18}
              textAnchor="end"
              fontSize="13.5"
              fontWeight={isHero || isCap ? '700' : '600'}
              fill={isHero ? '#143A73' : isCap ? '#C42B22' : '#1E293B'}
            >
              {item.label}
            </text>
            <rect x={lBarX0} y={y + 4} width={w} height="18" fill={col} rx="3" />
            <text
              x={lBarX0 + w + 8}
              y={y + 18}
              fontSize="14"
              fontWeight="800"
              fill={col}
              fontFamily="var(--font-mono)"
            >
              +{item.delta.toFixed(2)} dB
            </text>
          </g>
        );
      })}

      <text x="18" y="404" fontSize="13.2" fontWeight="700" fill="#143A73">
        保相位一步 (+0.55 dB) = 参数翻四倍 (+0.05 dB) 的 11 倍杠杆
      </text>

      {/* ==================== RIGHT: CAPACITY SATURATION VS MFU ==================== */}
      <text x="614" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 通道扩容：精度迅速饱和 vs 4090 MFU 飙升
      </text>

      {/* Inline Legend */}
      <line x1="616" y1="56" x2="642" y2="56" stroke="#143A73" strokeWidth="3" />
      <circle cx="629" cy="56" r="4" fill="#143A73" />
      <text x="650" y="61" fontSize="13" fontWeight="700" fill="#143A73">
        PSNR-Y (左轴, dB)
      </text>

      <line x1="818" y1="56" x2="844" y2="56" stroke="#0D6E68" strokeWidth="2.8" strokeDasharray="6 3" />
      <rect x="827" y="52" width="8" height="8" fill="#0D6E68" />
      <text x="852" y="61" fontSize="13" fontWeight="700" fill="#0D6E68">
        4090 MFU (右轴, %)
      </text>

      {/* Left Y ticks (PSNR) */}
      {[33.7, 33.9, 34.1, 34.2].map((v) => {
        const y = yPsnr(v);
        return (
          <g key={v}>
            <line x1={rX0} y1={y} x2={rX0 + rW} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={rX0 - 8} y={y + 4.5} textAnchor="end" fontSize="12.5" fill="#143A73" fontFamily="var(--font-mono)">
              {v.toFixed(1)}
            </text>
          </g>
        );
      })}

      {/* Right Y ticks (MFU) */}
      {[10, 20, 30, 40].map((v) => {
        const y = yMfu(v);
        return (
          <text key={v} x={rX0 + rW + 8} y={y + 4.5} fontSize="12.5" fontWeight="600" fill="#0D6E68" fontFamily="var(--font-mono)">
            {v}%
          </text>
        );
      })}

      {/* Saturation shaded zone b64 -> b128 */}
      <rect x={xIdx(3)} y={rY0} width={xIdx(4) - xIdx(3)} height={rH} fill="#FEF2F2" opacity="0.72" />
      <text x={(xIdx(3) + xIdx(4)) / 2 + 12} y={rY0 + rH - 94} textAnchor="middle" fontSize="12" fontWeight="700" fill="#C42B22">
        4× 参数
      </text>
      <text x={(xIdx(3) + xIdx(4)) / 2 + 12} y={rY0 + rH - 77} textAnchor="middle" fontSize="12" fontWeight="700" fill="#C42B22">
        仅 +0.05 dB
      </text>

      {/* DiT-S 33.76 dB reference line */}
      <line x1={rX0} y1={yDit} x2={rX0 + rW} y2={yDit} stroke="#C42B22" strokeWidth="1.5" strokeDasharray="5 4" />
      <text x={rX0 + rW - 6} y={yDit + 16} textAnchor="end" fontSize="12.2" fontWeight="700" fill="#C42B22">
        DiT-S 34M 实测参考：33.76 dB (30.8% MFU)
      </text>

      {/* MFU curve */}
      <polyline points={mfuPts} fill="none" stroke="#0D6E68" strokeWidth="2.8" strokeDasharray="6 3" />
      {/* PSNR curve */}
      <polyline points={psnrPts} fill="none" stroke="#143A73" strokeWidth="3.2" />

      {/* Points & clean non-overlapping value labels */}
      {CAPACITY_MFU_CURVE.map((d, i) => {
        const x = xIdx(i);
        const yp = yPsnr(d.psnr);
        const ym = yMfu(d.mfu);
        const active = hoveredCap === i;
        const psnrLabelY = i === 2 ? yp + 20 : yp - 12;
        const mfuLabelY = i === 4 ? ym + 22 : i === 0 ? ym + 20 : ym + 20;

        return (
          <g
            key={d.width}
            onMouseEnter={() => setHoveredCap(i)}
            onMouseLeave={() => setHoveredCap(null)}
            style={{ cursor: 'pointer' }}
          >
            <circle cx={x} cy={yp} r={active ? 7 : 5.5} fill="#143A73" stroke="#FFFFFF" strokeWidth="2" />
            <text
              x={i === 4 ? x - 2 : x}
              y={psnrLabelY}
              textAnchor={i === 4 ? 'end' : 'middle'}
              fontSize="13"
              fontWeight="700"
              fill="#143A73"
              fontFamily="var(--font-mono)"
            >
              {d.psnr.toFixed(2)}
            </text>

            <rect
              x={x - (active ? 5 : 4)}
              y={ym - (active ? 5 : 4)}
              width={active ? 10 : 8}
              height={active ? 10 : 8}
              fill="#0D6E68"
              stroke="#FFFFFF"
              strokeWidth="1.8"
            />
            {(i === 0 || i === 3 || i === 4 || active) && (
              <text
                x={i === 4 ? x - 8 : x}
                y={mfuLabelY}
                textAnchor={i === 4 ? 'end' : 'middle'}
                fontSize="12.5"
                fontWeight="700"
                fill="#0D6E68"
                fontFamily="var(--font-mono)"
              >
                {d.mfu.toFixed(1)}%
              </text>
            )}

            <text x={x} y={rY0 + rH + 22} textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0F172A" fontFamily="var(--font-mono)">
              {d.width}
            </text>
            <text x={x} y={rY0 + rH + 40} textAnchor="middle" fontSize="12.5" fill="#475569" fontFamily="var(--font-mono)">
              {d.params}
            </text>
          </g>
        );
      })}

      {/* Axes */}
      <line x1={rX0} y1={rY0} x2={rX0} y2={rY0 + rH} stroke="#143A73" strokeWidth="1.5" />
      <line x1={rX0 + rW} y1={rY0} x2={rX0 + rW} y2={rY0 + rH} stroke="#0D6E68" strokeWidth="1.5" />
      <line x1={rX0} y1={rY0 + rH} x2={rX0 + rW} y2={rY0 + rH} stroke="#0F172A" strokeWidth="1.5" />

      <text x="614" y="404" fontSize="13" fontWeight="700" fill="#0D6E68">
        交付定点 b64（18.7M）：兼顾甜点精度与 7.4× 高吞吐
      </text>
    </svg>
  );
};
