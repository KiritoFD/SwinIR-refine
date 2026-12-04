import React from 'react';
import { SHIFT_SENSITIVITY, SPECTRAL_OCTAVES } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const DiagnosisProbeChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Left chart: radial spectral power ratio across 5 octaves
  const lx = 76;
  const ly = 78;
  const lw = 446;
  const lh = 224;
  const maxRatio = 1.2;
  const toLY = (v: number) => ly + lh - (v / maxRatio) * lh;
  const y100 = toLY(1.0);

  // Right chart: subpixel shift sensitivity curve (0.2 to 1.0 px)
  const rx = 618;
  const ry = 78;
  const rw = 448;
  const rh = 224;
  const minP = 26;
  const maxP = 40;
  const toRX = (px: number) => rx + ((px - 0.15) / 0.92) * rw;
  const toRY = (psnr: number) => ry + rh - ((psnr - minP) / (maxP - minP)) * rh;

  const curvePath = SHIFT_SENSITIVITY.map((pt, i) =>
    `${i === 0 ? 'M' : 'L'} ${toRX(pt.px).toFixed(1)} ${toRY(pt.psnr).toFixed(1)}`
  ).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="真实超分免训练物理探针：高频功率缺口与亚像素位移敏感度"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />

      {/* Center vertical divider */}
      <line x1="556" y1="24" x2="556" y2="396" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: SPECTRAL GAP ==================== */}
      <text x="32" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        探针 1 · 径向频谱功率比（预测 / 真值）
      </text>
      <text x="32" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        中低频功率已基本恢复（≥1.007），缺口集中于最高倍频程 1/4–1/2
      </text>

      {/* Grid lines */}
      {[0.0, 0.4, 0.8, 1.0, 1.2].map((tick) => {
        const y = toLY(tick);
        const isRef = tick === 1.0;
        return (
          <g key={tick}>
            <line
              x1={lx}
              y1={y}
              x2={lx + lw}
              y2={y}
              stroke={isRef ? '#0D6E68' : '#E2E8F0'}
              strokeWidth={isRef ? 1.5 : 1}
              strokeDasharray={isRef ? '5 4' : undefined}
            />
            <text
              x={lx - 10}
              y={y + 4}
              textAnchor="end"
              fill={isRef ? '#0D6E68' : '#64748B'}
              fontSize="11.5"
              fontWeight={isRef ? '700' : '500'}
              fontFamily={F_MONO}
            >
              {tick.toFixed(1)}
            </text>
          </g>
        );
      })}
      <text x={lx + lw - 4} y={y100 - 6} textAnchor="end" fill="#0D6E68" fontSize="11" fontWeight="700" fontFamily={F_SANS}>
        功率守恒线 (1.00)
      </text>

      {/* Bars */}
      {SPECTRAL_OCTAVES.map((oct, i) => {
        const slot = lw / SPECTRAL_OCTAVES.length;
        const bw = 54;
        const bx = lx + i * slot + (slot - bw) / 2;
        const by = toLY(oct.ratio);
        const bh = ly + lh - by;
        const fill =
          oct.status === 'gap' ? '#C42B22' : oct.status === 'mid' ? '#B45309' : '#143A73';

        return (
          <g key={oct.band}>
            <rect x={bx} y={by} width={bw} height={bh} fill={fill} rx="2" />
            <text
              x={bx + bw / 2}
              y={by - 8}
              textAnchor="middle"
              fill={fill}
              fontSize="13.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {oct.ratio.toFixed(3)}
            </text>
            <text
              x={bx + bw / 2}
              y={ly + lh + 20}
              textAnchor="middle"
              fill="#0F172A"
              fontSize="11.5"
              fontWeight="700"
              fontFamily={F_MONO}
            >
              {oct.band}
            </text>
            <text
              x={bx + bw / 2}
              y={ly + lh + 37}
              textAnchor="middle"
              fill={oct.status === 'gap' ? '#C42B22' : '#475569'}
              fontSize="11.5"
              fontWeight={oct.status === 'gap' ? '700' : '500'}
              fontFamily={F_SANS}
            >
              {oct.label}
            </text>
          </g>
        );
      })}

      {/* Axes */}
      <line x1={lx} y1={ly} x2={lx} y2={ly + lh} stroke="#334155" strokeWidth="1.2" />
      <line x1={lx} y1={ly + lh} x2={lx + lw} y2={ly + lh} stroke="#334155" strokeWidth="1.2" />

      {/* Bottom design directive box */}
      <rect x="32" y="352" width="496" height="50" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1" rx="2" />
      <text x="46" y="373" fill="#991B1B" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        缺失的是真实高频细节（纹理区最优线性增益 a* = 0.86 &lt; 1）
      </text>
      <text x="46" y="392" fill="#7F1D1D" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        → 引出架构设计：在训练端引入正交 Haar 高频子带监督（剔除低频 LL）
      </text>

      {/* ==================== RIGHT PANEL: SUBPIXEL SHIFT SENSITIVITY ==================== */}
      <text x="580" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        探针 2 · 亚像素位移敏感度与局部配准残差
      </text>
      <text x="580" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        模拟位移 0.3–0.4 px 即显著压低 PSNR，进入 34.4–35.7 dB 经验参考带
      </text>

      {/* Highlight empirical reference band 0.3–0.4 px (34.4–35.7 dB) */}
      <rect
        x={rx}
        y={toRY(35.7)}
        width={rw}
        height={toRY(34.4) - toRY(35.7)}
        fill="#FEF3C7"
        opacity="0.72"
      />
      <rect
        x={toRX(0.3)}
        y={ry}
        width={toRX(0.4) - toRX(0.3)}
        height={rh}
        fill="#FDE68A"
        opacity="0.45"
      />

      {/* Horizontal gridlines */}
      {[26, 30, 34, 38, 40].map((tick) => {
        const y = toRY(tick);
        return (
          <g key={tick}>
            <line x1={rx} y1={y} x2={rx + rw} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text
              x={rx - 10}
              y={y + 4}
              textAnchor="end"
              fill="#64748B"
              fontSize="11.5"
              fontFamily={F_MONO}
            >
              {tick}
            </text>
          </g>
        );
      })}
      <text x={rx - 36} y={ry - 8} fill="#475569" fontSize="11" fontWeight="700" fontFamily={F_SANS}>
        PSNR (dB)
      </text>

      {/* Vertical ticks */}
      {[0.2, 0.3, 0.4, 0.5, 1.0].map((px) => {
        const x = toRX(px);
        return (
          <g key={px}>
            <line x1={x} y1={ry + rh} x2={x} y2={ry + rh + 5} stroke="#334155" strokeWidth="1.2" />
            <text
              x={x}
              y={ry + rh + 20}
              textAnchor="middle"
              fill="#0F172A"
              fontSize="11.5"
              fontWeight="700"
              fontFamily={F_MONO}
            >
              {px.toFixed(1)}
            </text>
          </g>
        );
      })}
      <text
        x={rx + rw / 2}
        y={ry + rh + 37}
        textAnchor="middle"
        fill="#475569"
        fontSize="11.5"
        fontWeight="600"
        fontFamily={F_SANS}
      >
        模拟亚像素位移幅值（px）
      </text>

      {/* Curve + points */}
      <path d={curvePath} fill="none" stroke="#143A73" strokeWidth="2.8" />
      {SHIFT_SENSITIVITY.map((pt) => {
        const cx = toRX(pt.px);
        const cy = toRY(pt.psnr);
        const isBand = pt.px === 0.3 || pt.px === 0.4;
        const labelDx = pt.px === 0.2 ? 12 : pt.px === 0.3 ? -12 : pt.px === 0.4 ? 12 : pt.px === 0.5 ? -10 : -4;
        const labelDy = pt.px === 0.2 ? -10 : pt.px === 0.3 ? 18 : pt.px === 0.4 ? -11 : pt.px === 0.5 ? 20 : -14;
        const anchor = pt.px === 0.3 || pt.px === 0.5 || pt.px === 1.0 ? 'end' : 'start';
        return (
          <g key={pt.px}>
            <circle
              cx={cx}
              cy={cy}
              r={isBand ? 5.5 : 4.2}
              fill={isBand ? '#B45309' : '#143A73'}
              stroke="#FFFFFF"
              strokeWidth="1.5"
            />
            <text
              x={cx + labelDx}
              y={cy + labelDy}
              textAnchor={anchor}
              fill={isBand ? '#92400E' : '#0F172A'}
              fontSize="12"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {pt.psnr.toFixed(1)}
            </text>
          </g>
        );
      })}

      {/* Band annotation card in upper-right empty space */}
      <rect x="786" y="88" width="276" height="76" fill="#FFFBEB" stroke="#F59E0B" strokeWidth="1.1" rx="2" />
      <text x="798" y="110" fill="#92400E" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        经验参考带：34.4 – 35.7 dB
      </text>
      <text x="798" y="130" fill="#78350F" fontSize="11.5" fontFamily={F_SANS}>
        8×8 网格检测到非平滑局部配准残差
      </text>
      <text x="798" y="150" fill="#78350F" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
        0.476 px (27.3× 噪底) · 噪底 49.05 dB
      </text>

      {/* Axes */}
      <line x1={rx} y1={ry} x2={rx} y2={ry + rh} stroke="#334155" strokeWidth="1.2" />
      <line x1={rx} y1={ry + rh} x2={rx + rw} y2={ry + rh} stroke="#334155" strokeWidth="1.2" />

      {/* Bottom design directive box */}
      <rect x="580" y="352" width="508" height="50" fill="#EFF6FF" stroke="#93C5FD" strokeWidth="1" rx="2" />
      <text x="594" y="373" fill="#143A73" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        亚像素相位偏差显著降低重建保真度（0.5 px 即跌至 32.9 dB）
      </text>
      <text x="594" y="392" fill="#1E3A8A" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        → 引出架构设计：采用全分辨率 Stride-1 入口，避免浅层过早压缩空间网格
      </text>
    </svg>
  );
};
