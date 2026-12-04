import React from 'react';
import { ARCH_EVIDENCE_CHAIN, RECEPTIVE_FIELD_LEVELS } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const AttentionReceptiveFieldChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Bottom-left bar comparison: DiT-S 34M (33.76) vs U-Net 5M (33.94) vs WaveSR 18.7M (34.11)
  const minP = 33.4;
  const maxP = 34.25;
  const barX = 166;
  const barW = 214;
  const toBW = (v: number) => ((v - minP) / (maxP - minP)) * barW;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="Attention is not all you need：多尺度感受野分工与深层 Attention 放置位置"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />

      {/* Center vertical divider */}
      <line x1="468" y1="20" x2="468" y2="402" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: DiT FULL-RES GLOBAL ATTN + EVIDENCE ==================== */}
      <text x="26" y="32" fill="#C42B22" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        DiT-S：高分辨率全局 Token 两两交互
      </text>
      <text x="26" y="51" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        光学退化 y(p) = Σ k_p(q)x(q) + ε(p) 具有局部性，全图交互错配优先级
      </text>

      {/* DiT 8x8 token grid visualization with dense all-to-all lines */}
      <rect x="26" y="64" width="420" height="162" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.1" rx="2" />

      {/* Left sub-block: 6x6 dense token grid */}
      <g transform="translate(46, 80)">
        {Array.from({ length: 6 }).map((_, r) =>
          Array.from({ length: 6 }).map((__, c) => (
            <rect
              key={`${r}-${c}`}
              x={c * 21}
              y={r * 21}
              width="17"
              height="17"
              fill={(r === 2 && c === 2) ? '#C42B22' : '#FFFFFF'}
              stroke="#DC2626"
              strokeWidth="0.9"
              rx="1.5"
            />
          ))
        )}
        {/* Global attention rays from center token (2,2) to distant tokens */}
        {[
          [0, 0], [0, 5], [5, 0], [5, 5], [0, 3], [5, 2], [1, 5], [4, 0],
        ].map(([tr, tc], idx) => (
          <line
            key={idx}
            x1={2 * 21 + 8.5}
            y1={2 * 21 + 8.5}
            x2={tc * 21 + 8.5}
            y2={tr * 21 + 8.5}
            stroke="#C42B22"
            strokeWidth="1.1"
            opacity="0.55"
          />
        ))}
      </g>

      {/* Right sub-block: DiT cost stats */}
      <text x="192" y="96" fill="#991B1B" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        高分辨率无尺度分工 · O(N²d)
      </text>
      <text x="192" y="120" fill="#0F172A" fontSize="12.5" fontWeight="700" fontFamily={F_MONO}>
        N = 4,096 tokens
      </text>
      <text x="192" y="142" fill="#C42B22" fontSize="14.5" fontWeight="800" fontFamily={F_MONO}>
        16,777,216 两两交互
      </text>
      <line x1="192" y1="154" x2="430" y2="154" stroke="#FECACA" strokeWidth="1" />
      <text x="192" y="174" fill="#7F1D1D" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        · 把大量计算优先花在远距离全局交互
      </text>
      <text x="192" y="194" fill="#7F1D1D" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        · 缺乏内置二维局部邻域与平移等变偏置
      </text>
      <text x="192" y="214" fill="#7F1D1D" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        · 34M 参数未在小样本上兑现容量优势
      </text>

      {/* Bottom-left: Controlled Experimental Evidence (5M U-Net > 34M DiT-S) */}
      <text x="26" y="252" fill="#143A73" fontSize="14" fontWeight="800" fontFamily={F_SANS}>
        受控实验直接反证：5M U-Net 反超 34M DiT-S
      </text>
      <rect x="26" y="264" width="420" height="138" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1" rx="2" />

      {ARCH_EVIDENCE_CHAIN.map((row, idx) => {
        const y = 282 + idx * 38;
        const fill = row.kind === 'dit' ? '#C42B22' : row.kind === 'unet_sm' ? '#0D6E68' : '#143A73';
        const w = toBW(row.psnr);
        return (
          <g key={row.model}>
            <text x="38" y={y + 16} fill="#0F172A" fontSize="12" fontWeight="700" fontFamily={F_SANS}>
              {row.model}
            </text>
            <rect x={barX} y={y + 3} width={barW} height="18" fill="#E2E8F0" rx="2" />
            <rect x={barX} y={y + 3} width={w} height="18" fill={fill} rx="2" />
            <text
              x={barX + barW + 8}
              y={y + 16}
              fill={fill}
              fontSize="12.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {row.psnr.toFixed(2)}
            </text>
          </g>
        );
      })}
      <text x="38" y="393" fill="#475569" fontSize="10.2" fontWeight="600" fontFamily={F_SANS}>
        同协议实测 PSNR-Y：5M 小型 U-Net 反超 +0.18 dB，18.7M 领先 +0.35 dB
      </text>

      {/* ==================== RIGHT PANEL: WAVE-SR 4-LEVEL MULTI-SCALE PYRAMID ==================== */}
      <text x="492" y="32" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        WaveSR：多尺度感受野与空间精度的分工
      </text>
      <text x="492" y="51" fill="#475569" fontSize="12" fontFamily={F_MONO}>
        感受野递推：r_l = r_(l−1) + (k_l − 1) · j_(l−1) ,  j_l = j_(l−1) · s_l
      </text>

      {/* Core Slogan Banner */}
      <rect x="492" y="64" width="602" height="36" fill="#143A73" rx="2" />
      <text x="793" y="87" textAnchor="middle" fill="#FFFFFF" fontSize="14.5" fontWeight="800" fontFamily={F_SANS}>
        Convolution for Precision, Attention for Context.
      </text>

      {/* Column headers for pyramid table/diagram */}
      <text x="502" y="120" fill="#64748B" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        层级与分辨率
      </text>
      <text x="646" y="120" fill="#64748B" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        3×3 卷积感受野增量
      </text>
      <text x="804" y="120" fill="#64748B" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        算子分工与主要职责
      </text>
      <text x="1086" y="120" textAnchor="end" fill="#64748B" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        Attention 交互压缩
      </text>
      <line x1="492" y1="127" x2="1094" y2="127" stroke="#CBD5E1" strokeWidth="1" />

      {/* 4 Pyramid Levels */}
      {RECEPTIVE_FIELD_LEVELS.map((lv, idx) => {
        const y = 138 + idx * 54;
        const isAttn = lv.tokens !== null;
        const barWLevel = [122, 108, 96, 86][idx];
        const rfSize = [10, 16, 24, 34][idx];
        const rowFill = isAttn ? '#F0FDFA' : '#F8FAFC';
        const borderCol = isAttn ? '#5EEAD4' : '#CBD5E1';
        const tagCol = isAttn ? '#0D6E68' : '#143A73';

        return (
          <g key={lv.level}>
            <rect x="492" y={y} width="602" height="46" fill={rowFill} stroke={borderCol} strokeWidth="1" rx="2" />

            {/* Pyramid width bar representing spatial resolution */}
            <rect x="502" y={y + 11} width={barWLevel} height="24" fill={tagCol} rx="2" />
            <text x="510" y={y + 27} fill="#FFFFFF" fontSize="11.5" fontWeight="800" fontFamily={F_MONO}>
              {lv.level} · {lv.res}
            </text>

            {/* Receptive field nested visual square */}
            <rect
              x={670 - rfSize / 2}
              y={y + 23 - rfSize / 2}
              width={rfSize}
              height={rfSize}
              fill="none"
              stroke={tagCol}
              strokeWidth="1.8"
            />
            <rect x={668} y={y + 21} width="4" height="4" fill={tagCol} />
            <text x="698" y={y + 28} fill={tagCol} fontSize="13.5" fontWeight="800" fontFamily={F_MONO}>
              {lv.deltaRf}
            </text>

            {/* Role & Operator */}
            <text x="804" y={y + 20} fill="#0F172A" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
              {lv.role}
            </text>
            <text x="804" y={y + 37} fill="#475569" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
              {lv.op}
            </text>

            {/* Attention pairwise interaction count */}
            {lv.tokens ? (
              <g>
                <text x="1084" y={y + 20} textAnchor="end" fill="#0D6E68" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
                  {lv.tokens === 1024 ? '1,048,576 (16×↓)' : '65,536 (256×↓)'}
                </text>
                <text x="1084" y={y + 37} textAnchor="end" fill="#475569" fontSize="11" fontFamily={F_MONO}>
                  N = {lv.tokens} tokens
                </text>
              </g>
            ) : (
              <text x="1084" y={y + 27} textAnchor="end" fill="#64748B" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
                纯局部卷积 · 零全局开销
              </text>
            )}
          </g>
        );
      })}

      {/* Bottom 3 U-Net structural advantages strip */}
      <rect x="492" y="358" width="602" height="44" fill="#EFF6FF" stroke="#93C5FD" strokeWidth="1" rx="2" />
      <text x="506" y="376" fill="#143A73" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        U-Net 三项结构优势：  ① 浅层保精度（高分局部卷积）  ·  ② 深层扩感受野（低成本上下文）
      </text>
      <text x="506" y="394" fill="#1E3A8A" fontSize="12" fontWeight="700" fontFamily={F_SANS}>
        ③ 跳跃连接保细节（浅层空间特征直传解码器，避免全部信息挤过低分辨率瓶颈）
      </text>
    </svg>
  );
};
