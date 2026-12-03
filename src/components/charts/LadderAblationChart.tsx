import React, { useState } from 'react';
import { CAPACITY_MFU_CURVE, OFFICIAL_LADDER, TRACEABLE_ABLATIONS } from '../../data/slidesData';

export const LadderAblationChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredModel, setHoveredModel] = useState<number | null>(null);
  const [hoveredAbl, setHoveredAbl] = useState<number | null>(null);

  // Left: Official Ladder (12 rows)
  const lX0 = 150;
  const lY0 = 42;
  const lW = 286;
  const minP = 31.3;
  const maxP = 34.75;
  const xP = (v: number) => lX0 + ((v - minP) / (maxP - minP)) * lW;
  const rowStep = 22.5;

  // Right Top: Single-factor Ablation Bars (8 rows)
  const aX0 = 678;
  const aY0 = 42;
  const aW = 240;
  const maxD = 0.6;
  const ablStep = 17.5;

  // Right Bottom: Capacity Saturation vs MFU Dual-Axis
  const cX0 = 542;
  const cY0 = 204;
  const cW = 376;
  const cH = 98;
  const xCap = (i: number) => cX0 + (i / (CAPACITY_MFU_CURVE.length - 1)) * cW;
  const yPsnr = (p: number) => cY0 + cH - ((p - 33.72) / (34.24 - 33.72)) * cH;
  const yMfu = (m: number) => cY0 + cH - ((m - 0) / 40) * cH;

  const psnrPts = CAPACITY_MFU_CURVE.map((d, i) => `${xCap(i)},${yPsnr(d.psnr)}`).join(' ');
  const mfuPts = CAPACITY_MFU_CURVE.map((d, i) => `${xCap(i)},${yMfu(d.mfu)}`).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="统一 A-strict 官方重训基线阶梯与单因子消融及容量饱和双轴图"
    >
      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />
      <line x1="486" y1="20" x2="486" y2="322" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: 12-MODEL A-STRICT LADDER ==================== */}
      <text x="16" y="23" fontSize="13.2" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. 统一 A-strict 全图重训阶梯（PSNR-Y +TTA, dB）
      </text>

      {/* Reference line at 34.4 dB (×2 empirical band lower edge) */}
      <line
        x1={xP(34.4)}
        y1={lY0 - 4}
        x2={xP(34.4)}
        y2={lY0 + OFFICIAL_LADDER.length * rowStep - 2}
        stroke="#B83227"
        strokeWidth="1.1"
        strokeDasharray="4 3"
      />
      <text x={xP(34.4) - 4} y={lY0 - 8} textAnchor="end" fontSize="9.2" fontWeight="600" fill="#B83227">
        ×2 参考带下界 34.4
      </text>

      {OFFICIAL_LADDER.map((row, i) => {
        const val = row.psnrTta ?? row.psnrRaw;
        const y = lY0 + i * rowStep;
        const bw = Math.max(8, xP(val) - lX0);
        const isHover = hoveredModel === i;
        const fill =
          row.tier === 'extended'
            ? '#0F6B66'
            : row.tier === 'wavesr'
              ? '#163A70'
              : row.tier === 'unet'
                ? '#3B6CB7'
                : row.tier === 'floor'
                  ? '#CBD5E1'
                  : '#94A3B8';

        return (
          <g
            key={row.name}
            onMouseEnter={() => setHoveredModel(i)}
            onMouseLeave={() => setHoveredModel(null)}
            style={{ cursor: 'pointer' }}
          >
            {isHover && <rect x="12" y={y - 1} width="466" height={rowStep - 1} fill="#F4F2EC" rx="2" />}
            <text
              x={lX0 - 7}
              y={y + 13}
              textAnchor="end"
              fontSize="9.8"
              fontWeight={row.tier === 'wavesr' || row.tier === 'unet' || row.tier === 'extended' ? '700' : '500'}
              fill={row.tier === 'wavesr' ? '#163A70' : row.tier === 'extended' ? '#0F6B66' : '#334155'}
            >
              {row.name}
            </text>
            <rect x={lX0} y={y + 3} width={bw} height="13.5" fill={fill} rx="1.5" />
            <text
              x={lX0 + bw + 5}
              y={y + 13}
              fontSize="9.8"
              fontWeight={row.tier === 'wavesr' || row.tier === 'extended' ? '700' : '500'}
              fill={row.tier === 'wavesr' ? '#163A70' : row.tier === 'extended' ? '#0F6B66' : '#475569'}
              fontFamily="var(--font-mono)"
            >
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Footnote / dynamic hover readout */}
      <text x="16" y="328" fontSize="9.2" fill="#656E7C" fontFamily="var(--font-mono)">
        {hoveredModel !== null
          ? `${OFFICIAL_LADDER[hoveredModel].name} · 参数 ${OFFICIAL_LADDER[hoveredModel].params} · SSIM ${OFFICIAL_LADDER[hoveredModel].ssimY.toFixed(4)} · MUSIQ ${OFFICIAL_LADDER[hoveredModel].musiq.toFixed(2)} · 工时 ${OFFICIAL_LADDER[hoveredModel].hours}`
          : '*含 3.2M 预训练  †早停（SwinIR 1.06M / HAT 0.20M）  ‡跨预算 41.2M+2.88M 样本'}
      </text>

      {/* ==================== RIGHT TOP: TRACEABLE SINGLE-FACTOR ABLATIONS ==================== */}
      <text x="504" y="23" fontSize="13.2" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 单因子可溯源消融（ΔPSNR-Y, dB）
      </text>

      {TRACEABLE_ABLATIONS.map((ab, i) => {
        const y = aY0 + i * ablStep;
        const bw = (ab.delta / maxD) * aW;
        const isHover = hoveredAbl === i;
        const fill =
          ab.category === 'arch'
            ? '#163A70'
            : ab.category === 'opt'
              ? '#245292'
              : ab.category === 'freq'
                ? '#0F6B66'
                : ab.category === 'cap'
                  ? '#B83227'
                  : '#94A3B8';

        return (
          <g
            key={ab.label}
            onMouseEnter={() => setHoveredAbl(i)}
            onMouseLeave={() => setHoveredAbl(null)}
            style={{ cursor: 'pointer' }}
          >
            <text
              x={aX0 - 7}
              y={y + 10.5}
              textAnchor="end"
              fontSize="9.5"
              fontWeight={ab.category === 'arch' || ab.category === 'cap' ? '700' : '500'}
              fill={ab.category === 'cap' ? '#B83227' : ab.category === 'arch' ? '#163A70' : '#334155'}
            >
              {ab.label}
            </text>
            <rect x={aX0} y={y + 2} width={aW} height="10.5" fill="#F4F2EC" rx="1.5" />
            <rect x={aX0} y={y + 2} width={Math.max(4, bw)} height="10.5" fill={fill} rx="1.5" opacity={isHover ? 1 : 0.92} />
            <text
              x={aX0 + bw + 5}
              y={y + 10.5}
              fontSize="9.5"
              fontWeight="700"
              fill={ab.category === 'cap' ? '#B83227' : '#14181F'}
              fontFamily="var(--font-mono)"
            >
              +{ab.delta.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* ==================== RIGHT BOTTOM: CAPACITY SATURATION VS MFU ==================== */}
      <line x1="504" y1="184" x2="964" y2="184" stroke="#E6E2D8" strokeWidth="1" />
      <text x="504" y="198" fontSize="12" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        C. 容量饱和（5M→72.5M 仅 +0.21 dB）vs 4090 MFU 飙升
      </text>

      {/* Subtle gridlines */}
      {[33.8, 34.0, 34.2].map((p) => (
        <g key={p}>
          <line x1={cX0} y1={yPsnr(p)} x2={cX0 + cW} y2={yPsnr(p)} stroke="#ECE9E1" strokeWidth="0.8" />
          <text x={cX0 - 6} y={yPsnr(p) + 3} textAnchor="end" fontSize="9" fill="#163A70" fontFamily="var(--font-mono)">
            {p.toFixed(1)}
          </text>
        </g>
      ))}
      {[10, 20, 35].map((m) => (
        <text key={m} x={cX0 + cW + 6} y={yMfu(m) + 3} textAnchor="start" fontSize="9" fill="#B46916" fontFamily="var(--font-mono)">
          {m}%
        </text>
      ))}

      {/* Curves */}
      <polyline points={mfuPts} fill="none" stroke="#C97B24" strokeWidth="2" strokeDasharray="5 3" />
      <polyline points={psnrPts} fill="none" stroke="#163A70" strokeWidth="2.2" />

      {/* DiT-S Reference X marker cleanly in open lower-right */}
      <g>
        <line x1={xCap(3) + 28} y1={yPsnr(33.76) - 4} x2={xCap(3) + 36} y2={yPsnr(33.76) + 4} stroke="#B83227" strokeWidth="1.8" />
        <line x1={xCap(3) + 36} y1={yPsnr(33.76) - 4} x2={xCap(3) + 28} y2={yPsnr(33.76) + 4} stroke="#B83227" strokeWidth="1.8" />
        <text x={xCap(3) + 22} y={yPsnr(33.76) + 3} textAnchor="end" fontSize="9.2" fontWeight="600" fill="#B83227" fontFamily="var(--font-mono)">
          DiT-S (34M) 33.76 dB
        </text>
      </g>

      {CAPACITY_MFU_CURVE.map((pt, i) => {
        const cx = xCap(i);
        const cyP = yPsnr(pt.psnr);
        const cyM = yMfu(pt.mfu);
        return (
          <g key={pt.width}>
            <rect x={cx - 3.5} y={cyM - 3.5} width="7" height="7" fill="#C97B24" />
            <circle cx={cx} cy={cyP} r="4" fill="#FFFFFF" stroke="#163A70" strokeWidth="2" />
            {/* Non-overlapping direct labels */}
            <text
              x={cx}
              y={i === 4 ? cyP + 14 : cyP - 8}
              textAnchor="middle"
              fontSize="9"
              fontWeight="700"
              fill="#163A70"
              fontFamily="var(--font-mono)"
            >
              {pt.psnr.toFixed(2)}
            </text>
            <text
              x={cx}
              y={i === 4 ? cyM - 7 : cyM + 13}
              textAnchor="middle"
              fontSize="8.8"
              fontWeight="600"
              fill="#B46916"
              fontFamily="var(--font-mono)"
            >
              {pt.mfu}%
            </text>
            <text x={cx} y={cY0 + cH + 14} textAnchor="middle" fontSize="9.2" fontWeight="600" fill="#334155" fontFamily="var(--font-mono)">
              {pt.width} ({pt.params})
            </text>
          </g>
        );
      })}

      <line x1={cX0} y1={cY0 + cH} x2={cX0 + cW} y2={cY0 + cH} stroke="#14181F" strokeWidth="1" />
      <text x={cX0} y="331" fontSize="9.2" fill="#656E7C">
        蓝实线：零预训练 PSNR-Y (dB) · 橙虚线：4090 MFU (%) · 宽64→宽128 参数 ×3.9 仅 +0.05 dB
      </text>
    </svg>
  );
};
