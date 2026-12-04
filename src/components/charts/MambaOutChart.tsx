import React from 'react';
import { MAMBA_CORE_FOUR } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const MambaOutChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Strictly 4 controlled rows on the right panel
  const minP = 31.2;
  const maxP = 34.25;
  const barX = 602;
  const barW = 398;
  const toW = (v: number) => ((v - minP) / (maxP - minP)) * barW;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="Mamba Out：三体蚂蚁爬墓碑二维拓扑对比与四组关键受控实验"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="564" y1="22" x2="564" y2="398" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: 2D TOPOLOGY VS 1D RASTER SCAN ==================== */}
      <text x="28" y="34" fill="#C42B22" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        几何代价：《三体Ⅱ》蚂蚁爬墓碑（2D 邻域 vs 1D 光栅）
      </text>
      <text x="28" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        图像二维近邻在展开为一维序列后被整行宽度 W 割裂
      </text>

      {/* Left sub-box: 2D Conv 3x3 Direct Neighborhood */}
      <rect x="28" y="70" width="246" height="226" fill="#F0FDFA" stroke="#5EEAD4" strokeWidth="1.2" rx="2" />
      <text x="151" y="94" textAnchor="middle" fill="#0D6E68" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        2D 局部卷积（天然邻域）
      </text>

      {/* 5x5 grid with 3x3 highlighted around P & Q */}
      <g transform="translate(66, 108)">
        {Array.from({ length: 5 }).map((_, r) =>
          Array.from({ length: 5 }).map((__, c) => {
            const in3x3 = r >= 1 && r <= 3 && c >= 1 && c <= 3;
            const isP = r === 1 && c === 2;
            const isQ = r === 2 && c === 2;
            const fill = isP
              ? '#143A73'
              : isQ
              ? '#0D6E68'
              : in3x3
              ? '#CCFBF1'
              : '#FFFFFF';
            return (
              <g key={`${r}-${c}`}>
                <rect
                  x={c * 34}
                  y={r * 28}
                  width="30"
                  height="24"
                  fill={fill}
                  stroke={in3x3 ? '#0D6E68' : '#CBD5E1'}
                  strokeWidth={in3x3 ? 1.4 : 0.9}
                  rx="2"
                />
                {isP && (
                  <text x={c * 34 + 15} y={r * 28 + 16} textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="800" fontFamily={F_MONO}>
                    P
                  </text>
                )}
                {isQ && (
                  <text x={c * 34 + 15} y={r * 28 + 16} textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="800" fontFamily={F_MONO}>
                    Q
                  </text>
                )}
              </g>
            );
          })
        )}
      </g>
      <text x="151" y="268" textAnchor="middle" fill="#0D6E68" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        垂直邻居 P 与 Q 距离 = 1 步
      </text>
      <text x="151" y="286" textAnchor="middle" fill="#115E59" fontSize="11" fontFamily={F_SANS}>
        一次 3×3 卷积直接耦合八邻域
      </text>

      {/* Right sub-box: 1D Raster Scan (Mamba) */}
      <rect x="290" y="70" width="252" height="226" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.2" rx="2" />
      <text x="416" y="94" textAnchor="middle" fill="#C42B22" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        1D 光栅扫描（行宽 W 割裂）
      </text>

      {/* Raster snake rows */}
      <g transform="translate(310, 114)">
        {[0, 1, 2, 3].map((row) => (
          <g key={row}>
            <line
              x1="8"
              y1={row * 30 + 10}
              x2="204"
              y2={row * 30 + 10}
              stroke="#DC2626"
              strokeWidth="1.8"
              strokeDasharray={row === 1 ? undefined : '4 3'}
            />
            {row < 3 && (
              <path
                d={`M 204 ${row * 30 + 10} C 216 ${row * 30 + 15}, 0 ${(row + 1) * 30 + 5}, 8 ${(row + 1) * 30 + 10}`}
                fill="none"
                stroke="#FCA5A5"
                strokeWidth="1.2"
              />
            )}
          </g>
        ))}

        {/* P on row 1, Q on row 2 directly underneath */}
        <rect x="92" y="28" width="28" height="22" fill="#143A73" rx="2" />
        <text x="106" y="43" textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="800" fontFamily={F_MONO}>
          P
        </text>
        <rect x="92" y="58" width="28" height="22" fill="#C42B22" rx="2" />
        <text x="106" y="73" textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="800" fontFamily={F_MONO}>
          Q
        </text>

        {/* Long 1D sequence bar showing gap Δ = W */}
        <rect x="0" y="108" width="212" height="24" fill="#FFFFFF" stroke="#DC2626" strokeWidth="1" rx="2" />
        <rect x="8" y="112" width="24" height="16" fill="#143A73" rx="1.5" />
        <text x="20" y="124" textAnchor="middle" fill="#FFFFFF" fontSize="10.5" fontWeight="800" fontFamily={F_MONO}>
          P
        </text>
        <text x="106" y="124" textAnchor="middle" fill="#C42B22" fontSize="11.5" fontWeight="800" fontFamily={F_MONO}>
          ← 跨越整行 W 步 →
        </text>
        <rect x="180" y="112" width="24" height="16" fill="#C42B22" rx="1.5" />
        <text x="192" y="124" textAnchor="middle" fill="#FFFFFF" fontSize="10.5" fontWeight="800" fontFamily={F_MONO}>
          Q
        </text>
      </g>

      <text x="416" y="268" textAnchor="middle" fill="#991B1B" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        序列状态被沿途 W 个无关像素冲淡
      </text>
      <text x="416" y="286" textAnchor="middle" fill="#7F1D1D" fontSize="11" fontFamily={F_SANS}>
        多方向扫描补救则叠高读写与计算开销
      </text>

      {/* Bottom quote strip */}
      <rect x="28" y="312" width="514" height="86" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1" rx="2" />
      <text x="44" y="338" fill="#0F172A" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        审慎论证边界（聚焦几何拓扑与受控质量）：
      </text>
      <text x="44" y="361" fill="#334155" fontSize="12" fontWeight="600" fontFamily={F_SANS}>
        · 不做泛化否定，只针对当前二维超分重建条件给出受控实证
      </text>
      <text x="44" y="382" fill="#C42B22" fontSize="12" fontWeight="700" fontFamily={F_SANS}>
        · 复杂一维扫描机制在收敛效率与最终保真度上均不敌经典卷积
      </text>

      {/* ==================== RIGHT PANEL: STRICTLY 4 CONTROLLED ROWS ==================== */}
      <text x="588" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        四组关键受控实验（RealSR V3 ×2 PSNR-Y）
      </text>
      <text x="588" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        等样本落差 −2.29 dB；喂至 4.7× 样本仍输给 0.59M 经典卷积 VDSR
      </text>

      {/* Bicubic 31.73 reference line */}
      <line
        x1={barX + toW(31.73)}
        y1="72"
        x2={barX + toW(31.73)}
        y2="318"
        stroke="#94A3B8"
        strokeWidth="1.3"
        strokeDasharray="4 4"
      />
      <text
        x={barX + toW(31.73)}
        y="334"
        textAnchor="middle"
        fill="#64748B"
        fontSize="11"
        fontWeight="700"
        fontFamily={F_MONO}
      >
        Bicubic 31.73
      </text>

      {MAMBA_CORE_FOUR.map((row, idx) => {
        const y = 80 + idx * 60;
        const w = Math.max(18, toW(row.psnr));
        const fill =
          row.kind === 'unet'
            ? '#143A73'
            : row.kind === 'anchor'
            ? '#0D6E68'
            : row.kind === 'mamba_hi'
            ? '#B45309'
            : '#C42B22';

        return (
          <g key={row.model}>
            <text x="588" y={y + 15} fill="#0F172A" fontSize="13" fontWeight="800" fontFamily={F_SANS}>
              {row.model}
            </text>
            <text x="1092" y={y + 15} textAnchor="end" fill="#64748B" fontSize="11.5" fontWeight="600" fontFamily={F_MONO}>
              参数 {row.params} · 样本 {row.samples}
            </text>

            <rect x={barX} y={y + 24} width={barW} height="22" fill="#E2E8F0" rx="2" />
            <rect x={barX} y={y + 24} width={w} height="22" fill={fill} rx="2" />

            <text
              x={barX + barW + 10}
              y={y + 40}
              fill={fill}
              fontSize="14.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {row.psnr.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Bottom synthesis box */}
      <rect x="588" y="348" width="504" height="50" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1" rx="2" />
      <text x="602" y="370" fill="#991B1B" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        核心结论：Mamba 1.54M (33.42) &lt; VDSR 0.59M (33.68) &lt; U-Net (33.97)
      </text>
      <text x="602" y="389" fill="#7F1D1D" fontSize="11.2" fontWeight="600" fontFamily={F_SANS}>
        同量级参数对照（0.43M vs 0.59M）与等样本对照双线证实：经典卷积更适合二维超分
      </text>
    </svg>
  );
};
