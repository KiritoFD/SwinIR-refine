import React, { useState } from 'react';
import { OFFICIAL_LADDER, WALLCLOCK_128M } from '../../data/slidesData';

export const OfficialLadderChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredRow, setHoveredRow] = useState<number | null>(null);
  const [hoveredWc, setHoveredWc] = useState<number | null>(null);

  // Left panel: 12-model A-strict PSNR-Y (+TTA) ladder
  const lNameEnd = 204;
  const lBarX0 = 216;
  const lBarW = 354;
  const lMin = 31.4;
  const lMax = 34.72;
  const xPsnr = (v: number) => lBarX0 + ((v - lMin) / (lMax - lMin)) * lBarW;
  const lStartY = 64;
  const lRowH = 24.5;

  const tierFill: Record<string, string> = {
    floor: '#94A3B8',
    baseline: '#64748B',
    unet: '#0D6E68',
    wavesr: '#143A73',
    extended: '#1D4ED8',
  };

  // Right panel: 1.28M wall-clock hours
  const rNameEnd = 824;
  const rBarX0 = 834;
  const rBarW = 196;
  const rStartY = 82;
  const rRowH = 38;
  const xHour = (h: number) => (h / 42) * rBarW;

  const rows = [...OFFICIAL_LADDER].reverse();

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="A-strict 12组模型全图评测阶梯榜与1.28M预算单卡工时对比"
    >
      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="658" y1="18" x2="658" y2="402" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: 12-MODEL A-STRICT LADDER ==================== */}
      <text x="18" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 统一 A-strict 官方全图评测阶梯（PSNR-Y, +TTA）
      </text>

      {/* Grid ticks */}
      {[32.0, 33.0, 34.0, 34.5].map((tick) => {
        const x = xPsnr(tick);
        return (
          <g key={tick}>
            <line x1={x} y1={lStartY - 8} x2={x} y2={lStartY + rows.length * lRowH} stroke="#E2E8F0" strokeWidth="1" />
            <text x={x} y={lStartY + rows.length * lRowH + 17} textAnchor="middle" fontSize="12.5" fill="#475569" fontFamily="var(--font-mono)">
              {tick.toFixed(1)}
            </text>
          </g>
        );
      })}

      {/* SwinIR 34.02 dashed benchmark line */}
      <line
        x1={xPsnr(34.02)}
        y1={lStartY - 12}
        x2={xPsnr(34.02)}
        y2={lStartY + rows.length * lRowH + 2}
        stroke="#C42B22"
        strokeWidth="1.4"
        strokeDasharray="4 3"
      />
      <text x={xPsnr(34.02) - 6} y={lStartY - 14} textAnchor="end" fontSize="12" fontWeight="700" fill="#C42B22">
        最强外部基线 SwinIR 34.02
      </text>

      {rows.map((row, idx) => {
        const val = row.psnrTta ?? row.psnrRaw;
        const y = lStartY + idx * lRowH;
        const w = Math.max(4, xPsnr(val) - lBarX0);
        const active = hoveredRow === idx;
        const isMain = row.name.includes('主交付');
        const isUnet = row.tier === 'unet';
        const col = tierFill[row.tier];

        return (
          <g
            key={row.name}
            onMouseEnter={() => setHoveredRow(idx)}
            onMouseLeave={() => setHoveredRow(null)}
            style={{ cursor: 'pointer' }}
          >
            {(isMain || isUnet || active) && (
              <rect
                x="14"
                y={y - 2}
                width="634"
                height={lRowH - 2}
                fill={isMain ? '#EFF6FF' : isUnet ? '#F0FDFA' : '#F8FAFC'}
                rx="3"
              />
            )}
            <text
              x={lNameEnd}
              y={y + 15.5}
              textAnchor="end"
              fontSize="13"
              fontWeight={isMain || isUnet ? '700' : '600'}
              fill={isMain ? '#143A73' : isUnet ? '#0D6E68' : '#1E293B'}
            >
              {row.name}
            </text>
            <rect
              x={lBarX0}
              y={y + 4}
              width={w}
              height="15"
              fill={col}
              opacity={active ? 1 : isMain || isUnet ? 0.96 : 0.84}
              rx="2.5"
            />
            <text
              x={lBarX0 + w + 8}
              y={y + 16}
              fontSize="13.2"
              fontWeight={isMain || isUnet ? '800' : '600'}
              fill={isMain ? '#143A73' : isUnet ? '#0D6E68' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}

      <text x="18" y="408" fontSize="12.5" fill="#475569">
        * 含 3.2M 退化预训练 · † 早停点实测 · ‡ 41.2M 跨预算参考（SSIM 0.9284 / DISTS 0.1138）
      </text>

      {/* ==================== RIGHT: 1.28M WALL-CLOCK SPEED ==================== */}
      <text x="680" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 同 1.28M 预算单卡 4090 训练工时
      </text>
      <text x="680" y="56" fontSize="13" fontWeight="600" fill="#475569">
        实测整轮壁钟时间（小时，越短越快）
      </text>

      {WALLCLOCK_128M.map((item, idx) => {
        const y = rStartY + idx * rRowH;
        const w = Math.max(8, xHour(item.hours));
        const active = hoveredWc === idx;
        const isFast = item.highlight;
        const isSlow = item.hours > 20;

        return (
          <g
            key={item.model}
            onMouseEnter={() => setHoveredWc(idx)}
            onMouseLeave={() => setHoveredWc(null)}
            style={{ cursor: 'pointer' }}
          >
            {(isFast || active) && (
              <rect x="674" y={y - 4} width="432" height="32" fill={isFast ? '#F0FDFA' : '#F8FAFC'} rx="4" />
            )}
            <text
              x={rNameEnd}
              y={y + 17}
              textAnchor="end"
              fontSize="13"
              fontWeight={isFast ? '700' : '600'}
              fill={isFast ? '#0D6E68' : '#1E293B'}
            >
              {item.model}
            </text>
            <rect
              x={rBarX0}
              y={y + 3}
              width={w}
              height="18"
              fill={isFast ? '#0D6E68' : isSlow ? '#C42B22' : '#64748B'}
              rx="3"
            />
            <text
              x={rBarX0 + w + 8}
              y={y + 17}
              fontSize="13.5"
              fontWeight="700"
              fill={isFast ? '#0D6E68' : isSlow ? '#C42B22' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {item.hours.toFixed(1)} h
            </text>
          </g>
        );
      })}

      {/* Bottom Summary Callout Box on Right */}
      <rect x="676" y="320" width="428" height="82" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.4" rx="6" />
      <text x="692" y="346" fontSize="14.5" fontWeight="800" fill="#143A73">
        逐图配对胜率：87 / 100 胜 SwinIR-classical
      </text>
      <text x="692" y="369" fontSize="12.5" fontWeight="700" fill="#0D6E68" fontFamily="var(--font-mono)">
        Wilcoxon p=1.31×10⁻¹⁴ · 1.6h 快 SRFormer/HAT ~25×
      </text>
      <text x="692" y="391" fontSize="12" fill="#475569">
        注：87/100 属无投影版 (34.41)；+WD-DCP 推至 34.46 dB
      </text>
    </svg>
  );
};
