import React, { useState } from 'react';
import { WDDCP_SWEEP } from '../../data/slidesData';

const INFER_ROWS = [
  { cfg: '单前向（无投影）', psnr: '34.31', dists: '0.1162', musiq: '56.02', hl: false },
  { cfg: '+ WD-DCP (η=0.12)', psnr: '34.38', dists: '0.1135', musiq: '55.51', hl: false },
  { cfg: '+ WD-DCP + TTA（交付）', psnr: '34.46', dists: '0.1138', musiq: '55.44', hl: true },
];

export const WddcpInferChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [selectedIdx, setSelectedIdx] = useState<number>(3); // η = 0.12
  const active = WDDCP_SWEEP[selectedIdx];

  // Right Panel: η Sweep Curve
  const eX0 = 656;
  const eY0 = 72;
  const eW = 428;
  const eH = 224;
  const xEta = (eta: number) => eX0 + (eta / 0.21) * eW;
  const yPsnr = (p: number) => eY0 + eH - ((p - 34.295) / (34.415 - 34.295)) * eH;
  const sweepLine = WDDCP_SWEEP.map((d) => `${xEta(d.eta)},${yPsnr(d.psnr)}`).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="推理端免训练 WD-DCP 冻结高频只纠低频原理及步长扫描图"
    >
      <defs>
        <marker id="arrInf" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0D6E68" />
        </marker>
      </defs>

      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="572" y1="20" x2="572" y2="400" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT: WD-DCP SYMMETRIC FREEZE ==================== */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        A. 推理端 WD-DCP：高频严格置零，仅修低频 LL
      </text>

      {/* 2x2 Subband Visual */}
      <g transform="translate(24, 58)">
        <rect x="0" y="0" width="102" height="68" fill="#0D6E68" rx="4" />
        <text x="51" y="29" textAnchor="middle" fontSize="15.5" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">Δ_LL</text>
        <text x="51" y="52" textAnchor="middle" fontSize="13.5" fill="#CCFBF1">保留修正</text>

        <rect x="110" y="0" width="102" height="68" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.5" strokeDasharray="5 3" rx="4" />
        <text x="161" y="29" textAnchor="middle" fontSize="15" fontWeight="700" fill="#C42B22" fontFamily="var(--font-mono)">α = 0</text>
        <text x="161" y="52" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#C42B22">HL 冻结</text>

        <rect x="0" y="76" width="102" height="68" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.5" strokeDasharray="5 3" rx="4" />
        <text x="51" y="105" textAnchor="middle" fontSize="15" fontWeight="700" fill="#C42B22" fontFamily="var(--font-mono)">α = 0</text>
        <text x="51" y="128" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#C42B22">LH 冻结</text>

        <rect x="110" y="76" width="102" height="68" fill="#FEF2F2" stroke="#FCA5A5" strokeWidth="1.5" strokeDasharray="5 3" rx="4" />
        <text x="161" y="105" textAnchor="middle" fontSize="15" fontWeight="700" fill="#C42B22" fontFamily="var(--font-mono)">α = 0</text>
        <text x="161" y="128" textAnchor="middle" fontSize="13.5" fontWeight="600" fill="#C42B22">HH 冻结</text>
      </g>

      <line x1="242" y1="130" x2="272" y2="130" stroke="#0D6E68" strokeWidth="2.2" markerEnd="url(#arrInf)" />

      {/* Formula & Unit test card */}
      <rect x="280" y="58" width="272" height="144" fill="#F0FDFA" stroke="#99F6E4" strokeWidth="1.4" rx="4" />
      <text x="296" y="86" fontSize="14" fontWeight="700" fill="#0F172A" fontFamily="var(--font-mono)">
        x_out = x̂ − IDWT([Δ_LL, 0])
      </text>
      <text x="296" y="114" fontSize="13.8" fontWeight="700" fill="#0D6E68">
        单测高频增量 = 0.000000
      </text>
      <text x="296" y="140" fontSize="13.5" fill="#1E293B">
        • 零微调、免训练，跨 SwinIR 同向有效
      </text>
      <text x="296" y="166" fontSize="13.5" fill="#1E293B">
        • 仅纠低频亮度，不动一像素纹理
      </text>
      <text x="296" y="190" fontSize="13.5" fontWeight="700" fill="#143A73">
        • DISTS 降低 2.1%（0.1162→0.1138）
      </text>

      {/* Clean Compact Comparison Table inside SVG */}
      <g transform="translate(24, 224)">
        <rect x="0" y="0" width="528" height="36" fill="#143A73" rx="3" />
        <text x="14" y="23" fontSize="13.5" fontWeight="700" fill="#FFFFFF">WaveSR (18.67M) 推理路径</text>
        <text x="286" y="23" textAnchor="end" fontSize="13.5" fontWeight="700" fill="#FFFFFF">PSNR-Y</text>
        <text x="396" y="23" textAnchor="end" fontSize="13.5" fontWeight="700" fill="#FFFFFF">DISTS ↓</text>
        <text x="514" y="23" textAnchor="end" fontSize="13.5" fontWeight="700" fill="#FFFFFF">MUSIQ ↑</text>

        {INFER_ROWS.map((r, i) => {
          const ry = 38 + i * 42;
          return (
            <g key={r.cfg}>
              <rect
                x="0"
                y={ry}
                width="528"
                height="40"
                fill={r.hl ? '#F0FDFA' : i % 2 === 1 ? '#F8FAFC' : '#FFFFFF'}
                stroke="#E2E8F0"
                strokeWidth="1"
              />
              <text x="14" y={ry + 25} fontSize="14" fontWeight={r.hl ? '700' : '600'} fill={r.hl ? '#143A73' : '#1E293B'}>
                {r.cfg}
              </text>
              <text x="286" y={ry + 25} textAnchor="end" fontSize="14.5" fontWeight="700" fill={r.hl ? '#143A73' : '#334155'} fontFamily="var(--font-mono)">
                {r.psnr}
              </text>
              <text x="396" y={ry + 25} textAnchor="end" fontSize="14.5" fontWeight="700" fill={r.hl ? '#0D6E68' : '#334155'} fontFamily="var(--font-mono)">
                {r.dists}
              </text>
              <text x="514" y={ry + 25} textAnchor="end" fontSize="14.5" fontWeight={i === 0 ? '700' : '500'} fill="#334155" fontFamily="var(--font-mono)">
                {r.musiq}
              </text>
            </g>
          );
        })}
      </g>

      {/* ==================== RIGHT: INTERACTIVE ETA SWEEP ==================== */}
      <text x="598" y="34" fontSize="18" fontWeight="700" fill="#0F172A" fontFamily="var(--font-sans)">
        B. 步长 η 稳健平台扫描（点击切换工作点）
      </text>

      {/* Plateau Shading [0.10, 0.20] */}
      <rect
        x={xEta(0.1)}
        y={eY0}
        width={xEta(0.2) - xEta(0.1)}
        height={eH}
        fill="#0D6E68"
        fillOpacity="0.1"
      />
      <text x={xEta(0.15)} y={eY0 + 22} textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0D6E68">
        34.38–34.39 dB 稳健平台
      </text>

      {/* Y gridlines */}
      {[34.31, 34.34, 34.37, 34.4].map((v) => {
        const y = yPsnr(v);
        return (
          <g key={v}>
            <line x1={eX0} y1={y} x2={eX0 + eW} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={eX0 - 10} y={y + 4.5} textAnchor="end" fontSize="13" fill="#475569" fontFamily="var(--font-mono)">
              {v.toFixed(2)}
            </text>
          </g>
        );
      })}

      <polyline points={sweepLine} fill="none" stroke="#143A73" strokeWidth="2.8" />

      {WDDCP_SWEEP.map((pt, i) => {
        const cx = xEta(pt.eta);
        const cy = yPsnr(pt.psnr);
        const isSel = i === selectedIdx;
        return (
          <g
            key={pt.eta}
            onClick={() => setSelectedIdx(i)}
            onMouseEnter={() => setSelectedIdx(i)}
            style={{ cursor: 'pointer' }}
          >
            <circle
              cx={cx}
              cy={cy}
              r={isSel ? 8 : 5.5}
              fill={isSel ? '#0D6E68' : '#FFFFFF'}
              stroke={isSel ? '#FFFFFF' : '#143A73'}
              strokeWidth="2.5"
            />
            <text
              x={cx}
              y={eY0 + eH + 24}
              textAnchor="middle"
              fontSize="13.5"
              fontWeight={isSel ? '700' : '600'}
              fill={isSel ? '#0D6E68' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {pt.eta.toFixed(2)}
            </text>
          </g>
        );
      })}

      <line x1={eX0} y1={eY0 + eH} x2={eX0 + eW} y2={eY0 + eH} stroke="#0F172A" strokeWidth="1.5" />

      {/* Interactive readout + Honest GT MANIQA note */}
      <rect x="596" y="336" width="504" height="62" fill="#FFFBEB" stroke="#FDE68A" strokeWidth="1.2" rx="4" />
      <text x="612" y="361" fontSize="13.5" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
        η = {active.eta.toFixed(2)} · 单前向 {active.psnr.toFixed(4)} dB · SSIM {active.ssim.toFixed(4)}
        {active.dists !== null ? ` · DISTS ${active.dists.toFixed(4)}` : ''}
      </text>
      <text x="612" y="385" fontSize="12.5" fill="#92400E" fontWeight="600">
        感知权衡：真值 GT MANIQA 仅 0.3273（低于重建），以保真与 DISTS 为主
      </text>
    </svg>
  );
};
