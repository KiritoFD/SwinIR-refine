import React, { useState } from 'react';
import { UNET_SHAPE_COMPARE } from '../../data/slidesData';

export const ArchitectureChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [hoveredLevel, setHoveredLevel] = useState<number | null>(null);

  // Right chart geometry (1:1:2:8 vs 1:2:4:4 Parameter Distribution)
  const rX0 = 640;
  const rY0 = 56;
  const rW = 315;
  const rH = 216;
  const yScale = (pct: number) => rY0 + rH - (pct / 100) * rH;

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="WaveSR Stride-1 残差 U-Net 空间分工架构与 1:2:4:4 解析通道配比图"
    >
      <defs>
        <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#334155" />
        </marker>
        <marker id="arrCobalt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#163A70" />
        </marker>
        <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F6B66" />
        </marker>
      </defs>

      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />
      <line x1="590" y1="22" x2="590" y2="318" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: SWISS ARCHITECTURAL SCHEMATIC ==================== */}
      <text x="20" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. WaveSR（18.67M）空间尺度分工：浅层卷积 · 深层注意力
      </text>

      {/* Subtle architectural zone bands */}
      <rect x="148" y="42" width="424" height="122" fill="#F8F7F4" stroke="#E6E2D8" strokeWidth="0.9" rx="2" />
      <text x="158" y="57" fontSize="9.8" fontWeight="700" fill="#163A70">
        浅层高分网格（128² / 64²）· 规则 3×3 卷积守亚像素相位
      </text>

      <rect x="148" y="172" width="424" height="98" fill="#F2F6FA" stroke="#D1DCE8" strokeWidth="0.9" rx="2" />
      <text x="158" y="187" fontSize="9.8" fontWeight="700" fill="#0F6B66">
        深层低分网格（32² / 16²）· 空间点数缩减 16–64× 后启自注意力
      </text>

      {/* LR Input -> Bicubic -> Stem */}
      <rect x="18" y="72" width="68" height="46" fill="#F1EFEA" stroke="#656E7C" strokeWidth="1.2" rx="2" />
      <text x="52" y="92" textAnchor="middle" fontSize="11" fontWeight="700" fill="#14181F">LR 输入</text>
      <text x="52" y="108" textAnchor="middle" fontSize="9.5" fill="#656E7C" fontFamily="var(--font-mono)">64×64</text>

      <line x1="86" y1="95" x2="152" y2="95" stroke="#334155" strokeWidth="1.3" markerEnd="url(#arrDark)" />
      <text x="119" y="88" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="#163A70" fontFamily="var(--font-mono)">
        Bicubic ×2
      </text>
      <text x="119" y="109" textAnchor="middle" fontSize="8.8" fill="#656E7C">
        Stride-1 入口
      </text>

      {/* L1 Enc */}
      <rect x="158" y="68" width="94" height="40" fill="#FFFFFF" stroke="#163A70" strokeWidth="1.4" rx="2" />
      <text x="205" y="85" textAnchor="middle" fontSize="10.8" fontWeight="700" fill="#163A70">L1 编码 · 64ch</text>
      <text x="205" y="100" textAnchor="middle" fontSize="9.2" fill="#475569" fontFamily="var(--font-mono)">128² · c·s=8192</text>

      {/* L2 Enc */}
      <rect x="188" y="118" width="94" height="38" fill="#FFFFFF" stroke="#163A70" strokeWidth="1.3" rx="2" />
      <text x="235" y="134" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#163A70">L2 编码 · 128ch</text>
      <text x="235" y="148" textAnchor="middle" fontSize="9.2" fill="#475569" fontFamily="var(--font-mono)">64² · c·s=8192</text>
      <line x1="205" y1="108" x2="215" y2="117" stroke="#163A70" strokeWidth="1.2" markerEnd="url(#arrCobalt)" />

      {/* L3 Enc + Attn */}
      <rect x="218" y="196" width="102" height="38" fill="#FFFFFF" stroke="#0F6B66" strokeWidth="1.4" rx="2" />
      <text x="269" y="212" textAnchor="middle" fontSize="10.3" fontWeight="700" fill="#0F6B66">L3 + 自注意力</text>
      <text x="269" y="226" textAnchor="middle" fontSize="9.2" fill="#475569" fontFamily="var(--font-mono)">32² · 256ch</text>
      <line x1="242" y1="156" x2="255" y2="193" stroke="#163A70" strokeWidth="1.2" markerEnd="url(#arrCobalt)" />

      {/* L4 Bottleneck */}
      <rect x="334" y="226" width="98" height="36" fill="#163A70" stroke="#163A70" strokeWidth="1.2" rx="2" />
      <text x="383" y="241" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF">L4 瓶颈 + Attn</text>
      <text x="383" y="255" textAnchor="middle" fontSize="9.2" fill="#D4A24C" fontFamily="var(--font-mono)">16² · 256ch</text>
      <line x1="320" y1="224" x2="332" y2="238" stroke="#0F6B66" strokeWidth="1.2" markerEnd="url(#arrTeal)" />

      {/* L3' Dec + Attn */}
      <rect x="446" y="196" width="104" height="38" fill="#FFFFFF" stroke="#0F6B66" strokeWidth="1.4" rx="2" />
      <text x="498" y="212" textAnchor="middle" fontSize="10.3" fontWeight="700" fill="#0F6B66">L3&apos; + 自注意力</text>
      <text x="498" y="226" textAnchor="middle" fontSize="9.2" fill="#475569" fontFamily="var(--font-mono)">32² · 256ch</text>
      <line x1="432" y1="238" x2="444" y2="224" stroke="#0F6B66" strokeWidth="1.2" markerEnd="url(#arrTeal)" />

      {/* L2' Dec */}
      <rect x="462" y="118" width="96" height="38" fill="#FFFFFF" stroke="#0F6B66" strokeWidth="1.3" rx="2" />
      <text x="510" y="134" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0F6B66">L2&apos; 解码 · 128ch</text>
      <text x="510" y="148" textAnchor="middle" fontSize="9.2" fill="#475569" fontFamily="var(--font-mono)">64² · ↑2</text>
      <line x1="502" y1="196" x2="508" y2="159" stroke="#0F6B66" strokeWidth="1.2" markerEnd="url(#arrTeal)" />

      {/* L1' Zero-init Head */}
      <rect x="458" y="68" width="106" height="40" fill="#0F6B66" stroke="#0F6B66" strokeWidth="1.3" rx="2" />
      <text x="511" y="85" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#FFFFFF">L1&apos; 零初始化头</text>
      <text x="511" y="100" textAnchor="middle" fontSize="9.2" fill="#D4F2EE" fontFamily="var(--font-mono)">输出残差 Δy</text>
      <line x1="510" y1="118" x2="510" y2="111" stroke="#0F6B66" strokeWidth="1.2" markerEnd="url(#arrTeal)" />

      {/* Skip Connections */}
      <line x1="252" y1="88" x2="454" y2="88" stroke="#163A70" strokeWidth="1.2" strokeDasharray="5 3" markerEnd="url(#arrCobalt)" />
      <text x="354" y="82" textAnchor="middle" fontSize="9.4" fontWeight="600" fill="#163A70">
        全分辨率 Skip Concat（保留亚像素相位）
      </text>
      <line x1="282" y1="137" x2="458" y2="137" stroke="#94A3B8" strokeWidth="1" strokeDasharray="4 3" markerEnd="url(#arrDark)" />
      <line x1="320" y1="212" x2="442" y2="212" stroke="#94A3B8" strokeWidth="1" strokeDasharray="4 3" markerEnd="url(#arrDark)" />

      {/* Global Residual Highway */}
      <path
        d="M 119 114 L 119 294 L 511 294 L 511 274"
        fill="none"
        stroke="#14181F"
        strokeWidth="1.3"
        strokeDasharray="6 3"
      />
      <rect x="148" y="280" width="424" height="28" fill="#F8F7F4" stroke="#14181F" strokeWidth="0.9" rx="2" />
      <text x="360" y="298" textAnchor="middle" fontSize="10.3" fontWeight="700" fill="#14181F" fontFamily="var(--font-mono)">
        ŷ = Bicubic(y_LR) + f_θ(Bicubic(y_LR)) · 第 0 步严守 31.73 dB 地板
      </text>

      <text x="20" y="326" fontSize="10" fill="#656E7C">
        单因子归因：同 64 通道仅改 Stride-2 → Stride-1 即 +0.55 dB（33.56 → 34.11 dB）
      </text>

      {/* ==================== RIGHT PANEL: 1:2:4:4 SCALING LAW ==================== */}
      <text x="612" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 解析推导 c_l · s_l = 8192 → 1:2:4:4
      </text>

      {/* Clean inline legend */}
      <rect x="612" y="34" width="10" height="10" fill="#A9B3C1" rx="1" />
      <text x="626" y="43" fontSize="10" fill="#475569">原 1:1:2:8（36.9M · 91.4% 挤在 L4）</text>
      <rect x="814" y="34" width="10" height="10" fill="#0F6B66" rx="1" />
      <text x="828" y="43" fontSize="10" fontWeight="600" fill="#0F6B66">1:2:4:4（18.7M）</text>

      {/* Gridlines */}
      {[0, 25, 50, 75, 100].map((tick) => {
        const y = yScale(tick);
        return (
          <g key={tick}>
            <line x1={rX0} y1={y} x2={rX0 + rW} y2={y} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={rX0 - 7} y={y + 4} textAnchor="end" fontSize="10" fill="#7B8492" fontFamily="var(--font-mono)">
              {tick}%
            </text>
          </g>
        );
      })}

      {/* Grouped bars */}
      {UNET_SHAPE_COMPARE.map((row, i) => {
        const slotW = rW / UNET_SHAPE_COMPARE.length;
        const barW = 24;
        const cx = rX0 + i * slotW + slotW / 2;
        const yOld = yScale(row.old1128);
        const yOpt = yScale(row.opt1244);
        const isHovered = hoveredLevel === i;

        return (
          <g
            key={row.level}
            onMouseEnter={() => setHoveredLevel(i)}
            onMouseLeave={() => setHoveredLevel(null)}
            style={{ cursor: 'pointer' }}
          >
            {/* Old 1:1:2:8 */}
            <rect
              x={cx - barW - 2}
              y={yOld}
              width={barW}
              height={rY0 + rH - yOld}
              fill={isHovered ? '#8C97A8' : '#A9B3C1'}
              rx="1.5"
            />
            <text
              x={cx - barW / 2 - 2}
              y={yOld - 5}
              textAnchor="middle"
              fontSize="9.6"
              fill="#656E7C"
              fontFamily="var(--font-mono)"
            >
              {row.old1128}%
            </text>

            {/* Optimal 1:2:4:4 */}
            <rect
              x={cx + 2}
              y={yOpt}
              width={barW}
              height={rY0 + rH - yOpt}
              fill={isHovered ? '#0A524E' : '#0F6B66'}
              rx="1.5"
            />
            <text
              x={cx + barW / 2 + 2}
              y={yOpt - 5}
              textAnchor="middle"
              fontSize="10"
              fontWeight="700"
              fill="#0F6B66"
              fontFamily="var(--font-mono)"
            >
              {row.opt1244}%
            </text>

            {/* Level label + FLOPs share */}
            <text x={cx} y={rY0 + rH + 17} textAnchor="middle" fontSize="10.2" fontWeight="600" fill="#14181F" fontFamily="var(--font-mono)">
              {row.level}
            </text>
            <text x={cx} y={rY0 + rH + 31} textAnchor="middle" fontSize="9.2" fill="#163A70" fontFamily="var(--font-mono)">
              FLOPs {row.flopsPct}%
            </text>
          </g>
        );
      })}

      <line x1={rX0} y1={rY0 + rH} x2={rX0 + rW} y2={rY0 + rH} stroke="#14181F" strokeWidth="1" />
      <text x={rX0} y="326" fontSize="9.8" fill="#656E7C" fontFamily="var(--font-mono)">
        P∝Σc² · F∝Σc²s² · M∝Σcs² → 前三级算力各稳 30.8%
      </text>
    </svg>
  );
};
