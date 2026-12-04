import React from 'react';
import { WAVELET_BASIS_COMPARE } from '../../data/slidesData';

export const WaveletTrainChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const bx0 = 754;
  const maxW = 240;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="训练端正交 Haar 高频分频监督、Muon 优化与单双路架构抉择图"
    >
      <defs>
        <marker id="arrWave" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#143A73" />
        </marker>
      </defs>

      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="572" y1="20" x2="572" y2="400" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: 2-LEVEL HAAR + 4-SHIFT + MUON ==================== */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 训练端：2 级正交 Haar 高频监督 + 4 向平移
      </text>

      {/* 2x2 Subband Visual */}
      <g transform="translate(24, 58)">
        <rect x="0" y="0" width="100" height="72" fill="#F1F5F9" stroke="#94A3B8" strokeWidth="1.5" strokeDasharray="5 3" rx="4" />
        <text x="50" y="31" textAnchor="middle" fontSize="16" fontWeight="700" fill="#64748B" fontFamily="var(--font-mono)">LL</text>
        <text x="50" y="54" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#64748B">显式剔除</text>

        <rect x="108" y="0" width="100" height="72" fill="#143A73" rx="4" />
        <text x="158" y="31" textAnchor="middle" fontSize="16" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">HL</text>
        <text x="158" y="54" textAnchor="middle" fontSize="13.5" fill="#DBEAFE">垂直边缘</text>

        <rect x="0" y="80" width="100" height="72" fill="#143A73" rx="4" />
        <text x="50" y="111" textAnchor="middle" fontSize="16" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">LH</text>
        <text x="50" y="134" textAnchor="middle" fontSize="13.5" fill="#DBEAFE">水平纹理</text>

        <rect x="108" y="80" width="100" height="72" fill="#0D6E68" rx="4" />
        <text x="158" y="111" textAnchor="middle" fontSize="16" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">HH</text>
        <text x="158" y="134" textAnchor="middle" fontSize="13.5" fill="#CCFBF1">对角高频</text>
      </g>

      <line x1="238" y1="134" x2="268" y2="134" stroke="#143A73" strokeWidth="2.2" markerEnd="url(#arrWave)" />

      {/* Three crisp engineering points beside subband box */}
      <rect x="276" y="58" width="276" height="152" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.2" rx="4" />
      <text x="292" y="86" fontSize="14.5" fontWeight="700" fill="#143A73">
        1. 剔除 LL 规避双摄测光漂移
      </text>
      <text x="292" y="110" fontSize="13.5" fill="#334155">
        梯度全压在 1/4–1/2 最高倍频程
      </text>
      <text x="292" y="142" fontSize="14.5" fontWeight="700" fill="#0D6E68">
        2. 4 向循环平移（推理零开销）
      </text>
      <text x="292" y="166" fontSize="13.5" fill="#334155">
        S₄ 消除离散下采样 1 px 移位敏感
      </text>
      <text x="292" y="196" fontSize="14" fontWeight="700" fill="#0F172A">
        单前向 MUSIQ 升至 <tspan fontFamily="var(--font-mono)" fill="#0D6E68">56.02</tspan>
      </text>

      {/* Formula bar */}
      <rect x="24" y="232" width="528" height="58" fill="#F1F5F9" stroke="#CBD5E1" strokeWidth="1.2" rx="4" />
      <text x="288" y="266" textAnchor="middle" fontSize="12.8" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
        L = ‖ŷ−y‖₁ + (λ/4) Σ_{'{δ∈S₄}'} ‖W_HF(T_δ ŷ − T_δ y)‖₁ (λ=8)
      </text>

      {/* Muon highlight card */}
      <rect x="24" y="308" width="528" height="88" fill="#F0FDFA" stroke="#99F6E4" strokeWidth="1.4" rx="4" />
      <text x="42" y="338" fontSize="15.5" fontWeight="700" fill="#0D6E68">
        叠加 Muon 二维权重正交优化（独立 +0.15 dB）
      </text>
      <text x="42" y="366" fontSize="13.8" fill="#1E293B">
        ≥2D 权重用 5 步 Newton-Schulz（lr=5e-3, mom=0.95），1D 保留 AdamW
      </text>
      <text x="42" y="388" fontSize="13.5" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
        零预训练同配方：AdamW 34.24 dB → Muon 34.39 dB（全 lr 段胜出）
      </text>

      {/* ==================== RIGHT: LOSS SPLIT VS DUAL-BRANCH SPLIT ==================== */}
      <text x="598" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 结构铁律：损失端分频 完胜 双路拆网
      </text>

      <text x="598" y="64" fontSize="14" fill="#475569">
        单次前向 PSNR-Y（dB）· 统一 RealSR V3 ×2 测试集
      </text>

      {WAVELET_BASIS_COMPARE.map((row, idx) => {
        const y = 84 + idx * 52;
        const bw = Math.max(14, ((row.psnr - 33.5) / (34.4 - 33.5)) * maxW);
        const fill = row.highlight ? '#0D6E68' : row.neg ? '#C42B22' : '#94A3B8';

        return (
          <g key={row.name}>
            <text
              x={bx0 - 12}
              y={y + 20}
              textAnchor="end"
              fontSize="14"
              fontWeight={row.highlight || row.neg ? '700' : '600'}
              fill={row.neg ? '#C42B22' : row.highlight ? '#0D6E68' : '#1E293B'}
            >
              {row.name}
            </text>
            <rect x={bx0} y={y + 4} width={maxW} height="24" fill="#F1F5F9" rx="3" />
            <rect x={bx0} y={y + 4} width={bw} height="24" fill={fill} rx="3" />
            <text
              x={bx0 + bw + 10}
              y={y + 21}
              fontSize="14"
              fontWeight="700"
              fill={row.neg ? '#C42B22' : row.highlight ? '#0D6E68' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {row.psnr.toFixed(2)} ({row.note})
            </text>
          </g>
        );
      })}

      {/* Bottom punchy takeaway box */}
      <rect x="598" y="346" width="500" height="50" fill="#FEF2F2" stroke="#FECACA" strokeWidth="1.2" rx="4" />
      <text x="616" y="377" fontSize="14.5" fontWeight="700" fill="#C42B22">
        强拆双路切断跨尺度交互立跌 −0.46 dB；db2/db4/DTCWT 均未超 Haar
      </text>
    </svg>
  );
};
