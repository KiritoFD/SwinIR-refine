import React from 'react';
import { WAVELET_BASIS_COMPARE } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const SpaceFreqWaveletChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Right panel bar scale: 33.6 to 34.4
  const minP = 33.65;
  const maxP = 34.4;
  const bx0 = 640;
  const bwMax = 352;
  const toW = (v: number) => ((v - minP) / (maxP - minP)) * bwMax;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="Space to U-Net, Frequency to Haar：训练补高频与推理纠低频统一对称结构图及小波基对比"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="606" y1="20" x2="606" y2="402" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: UNIFIED SYMMETRIC TRAIN-INFER DIAGRAM ==================== */}
      <text x="26" y="32" fill="#0D6E68" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        训练—推理对称结构：空间骨干统一学习，频域两端选择性约束
      </text>
      <text x="26" y="51" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        不拆分网络骨干；用同一正交 Haar 基分别约束训练高频与推理低频
      </text>

      {/* Shared Backbone Top Band */}
      <rect x="26" y="66" width="556" height="58" fill="#143A73" rx="2" />
      <text x="44" y="90" fill="#FFFFFF" fontSize="14" fontWeight="800" fontFamily={F_SANS}>
        单一 U-Net 空间骨干（全频段联合特征学习 · 绝不拆频）
      </text>
      <text x="44" y="111" fill="#DBEAFE" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        保留跨尺度与跨频段卷积特征交互，避免双路拆网导致的表示割裂
      </text>

      {/* Connector arrows down to Train (left) and Infer (right) */}
      <line x1="162" y1="124" x2="162" y2="146" stroke="#0D6E68" strokeWidth="2.2" />
      <polygon points="156,142 168,142 162,152" fill="#0D6E68" />

      <line x1="446" y1="124" x2="446" y2="146" stroke="#143A73" strokeWidth="2.2" />
      <polygon points="440,142 452,142 446,152" fill="#143A73" />

      {/* LEFT BRANCH: TRAINING (HF SUPERVISION) */}
      <rect x="26" y="152" width="268" height="162" fill="#F0FDFA" stroke="#5EEAD4" strokeWidth="1.2" rx="2" />
      <rect x="26" y="152" width="268" height="30" fill="#0D6E68" rx="2" />
      <text x="160" y="172" textAnchor="middle" fill="#FFFFFF" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        训练阶段 · Haar 管高频（核心方法）
      </text>
      <text x="40" y="203" fill="#0F172A" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
        L = L_pixel + λ · L_Haar-HF
      </text>

      {/* Subband badges (2x2 Haar grid) */}
      <g transform="translate(40, 214)">
        <rect x="0" y="0" width="44" height="26" fill="#E2E8F0" stroke="#94A3B8" strokeWidth="1" rx="1.5" />
        <text x="22" y="17" textAnchor="middle" fill="#64748B" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
          LL 剔除
        </text>
        <rect x="50" y="0" width="44" height="26" fill="#0D6E68" rx="1.5" />
        <text x="72" y="17" textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="800" fontFamily={F_MONO}>
          HL 监督
        </text>
        <rect x="0" y="32" width="44" height="26" fill="#0D6E68" rx="1.5" />
        <text x="22" y="49" textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="800" fontFamily={F_MONO}>
          LH 监督
        </text>
        <rect x="50" y="32" width="44" height="26" fill="#0D6E68" rx="1.5" />
        <text x="72" y="49" textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="800" fontFamily={F_MONO}>
          HH 监督
        </text>
      </g>

      <text x="148" y="232" fill="#115E59" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        · 2 级正交高频补足
      </text>
      <text x="148" y="250" fill="#115E59" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        · 剔除 LL 避测光漂移
      </text>
      <text x="148" y="268" fill="#115E59" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        · 4 向平移推理零开销
      </text>
      <text x="40" y="300" fill="#0D6E68" fontSize="11.5" fontWeight="800" fontFamily={F_MONO}>
        单因子增益：+0.13 dB (4向 +0.02)
      </text>

      {/* RIGHT BRANCH: INFERENCE (WD-DCP LOW-FREQ PROJECTION, EXPLORATORY) */}
      <rect x="310" y="152" width="272" height="162" fill="#EFF6FF" stroke="#93C5FD" strokeWidth="1.2" rx="2" />
      <rect x="310" y="152" width="272" height="30" fill="#143A73" rx="2" />
      <text x="446" y="172" textAnchor="middle" fill="#FFFFFF" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        推理阶段 · WD-DCP 纠低频（探索性）
      </text>
      <text x="322" y="203" fill="#0F172A" fontSize="11.8" fontWeight="800" fontFamily={F_MONO}>
        x_out = x̂ − IDWT([Δ_LL, 0, 0, 0])
      </text>

      {/* Subband badges (2x2 Haar grid — exact mirror!) */}
      <g transform="translate(324, 214)">
        <rect x="0" y="0" width="46" height="26" fill="#143A73" rx="1.5" />
        <text x="23" y="17" textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="800" fontFamily={F_MONO}>
          LL 修正
        </text>
        <rect x="52" y="0" width="46" height="26" fill="#E2E8F0" stroke="#94A3B8" strokeWidth="1" rx="1.5" />
        <text x="75" y="17" textAnchor="middle" fill="#64748B" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
          HL = 0
        </text>
        <rect x="0" y="32" width="46" height="26" fill="#E2E8F0" stroke="#94A3B8" strokeWidth="1" rx="1.5" />
        <text x="23" y="49" textAnchor="middle" fill="#64748B" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
          LH = 0
        </text>
        <rect x="52" y="32" width="46" height="26" fill="#E2E8F0" stroke="#94A3B8" strokeWidth="1" rx="1.5" />
        <text x="75" y="49" textAnchor="middle" fill="#64748B" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
          HH = 0
        </text>
      </g>

      <text x="434" y="232" fill="#1E3A8A" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        · 高频改写严格 0.000000
      </text>
      <text x="434" y="250" fill="#1E3A8A" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        · 仅按 η 校准低频观测
      </text>
      <text x="434" y="268" fill="#1E3A8A" fontSize="11" fontWeight="700" fontFamily={F_SANS}>
        · η∈[0.05, 0.20] 平坦稳定
      </text>
      <text x="324" y="300" fill="#143A73" fontSize="11.5" fontWeight="800" fontFamily={F_MONO}>
        探索性：34.41 → 34.46 dB
      </text>

      {/* Bottom 3-column Role Matrix */}
      <rect x="26" y="328" width="556" height="72" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1" rx="2" />
      <text x="42" y="350" fill="#0F172A" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        分工表：  骨干网络 = 全频段空间重建   |   附加损失 = 训练端专补高频   |   推理投影 = 冻结高频仅纠低频
      </text>
      <line x1="42" y1="360" x2="566" y2="360" stroke="#E2E8F0" strokeWidth="1" />
      <text x="40" y="381" fill="#475569" fontSize="10.6" fontWeight="600" fontFamily={F_SANS}>
        注：正式主结果采用无投影 WaveSR (34.41 dB, +TTA)；WD-DCP (34.46 dB) 单列为探索性低频一致结果。
      </text>

      {/* ==================== RIGHT PANEL: SINGLE VS DUAL + WAVELET BASIS ==================== */}
      <text x="630" y="32" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        关键受控对照：分频留在损失端，最简 Haar 已足够
      </text>
      <text x="630" y="51" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        RealSR V3 ×2 raw PSNR-Y (dB) · 拆分骨干直接下跌 −0.46 dB
      </text>

      {WAVELET_BASIS_COMPARE.map((row, idx) => {
        const y = 76 + idx * 54;
        const w = Math.max(24, toW(row.psnr));
        const fill = row.highlight
          ? '#0D6E68'
          : row.neg
          ? '#C42B22'
          : '#143A73';
        return (
          <g key={row.name}>
            <text
              x="630"
              y={y + 15}
              fill={row.neg ? '#C42B22' : '#0F172A'}
              fontSize="12.5"
              fontWeight="800"
              fontFamily={F_SANS}
            >
              {row.name}
            </text>
            <text x="1092" y={y + 15} textAnchor="end" fill="#64748B" fontSize="11" fontWeight="600" fontFamily={F_SANS}>
              {row.note}
            </text>
            <rect x={bx0} y={y + 23} width={bwMax} height="18" fill="#E2E8F0" rx="2" />
            <rect x={bx0} y={y + 23} width={w} height="18" fill={fill} rx="2" />
            <text
              x={bx0 + bwMax + 10}
              y={y + 37}
              fill={fill}
              fontSize="13.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {row.psnr.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Bottom right highlight box */}
      <rect x="630" y="346" width="464" height="54" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1" rx="2" />
      <text x="644" y="368" fill="#991B1B" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        两条清晰结论：① 拆网有害（33.85 vs 34.31，跌 0.46 dB）
      </text>
      <text x="644" y="388" fill="#7F1D1D" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        ② db2/db4 (34.27) 与 DTCWT (34.15) 均未超最简正交 2×2 Haar (34.28)
      </text>
    </svg>
  );
};
