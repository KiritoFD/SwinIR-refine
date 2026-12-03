import React, { useState } from 'react';
import { WDDCP_SWEEP } from '../../data/slidesData';

const BASIS_COMPARE = [
  { name: '单路 + Haar 4移位', psnr: 34.31, highlight: true, note: '本文采用' },
  { name: '单路 + Haar 基准', psnr: 34.28, highlight: false, note: '已饱和' },
  { name: '单路 + db2 / db4', psnr: 34.27, highlight: false, note: '无增益' },
  { name: '单路 + DTCWT', psnr: 34.15, highlight: false, note: '−0.16 dB' },
  { name: '双路小波拆频网', psnr: 33.85, highlight: false, neg: true, note: '−0.46 dB' },
];

export const WaveletLoopChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const [selectedEtaIdx, setSelectedEtaIdx] = useState<number>(3); // default η = 0.12
  const activePt = WDDCP_SWEEP[selectedEtaIdx];

  // Bottom-right η sweep chart geometry
  const eX0 = 560;
  const eY0 = 198;
  const eW = 385;
  const eH = 104;
  const xEta = (eta: number) => eX0 + (eta / 0.21) * eW;
  const yPsnr = (p: number) => eY0 + eH - ((p - 34.295) / (34.420 - 34.295)) * eH;
  const sweepLine = WDDCP_SWEEP.map((d) => `${xEta(d.eta)},${yPsnr(d.psnr)}`).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 980 340"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="Haar 正交棱镜双向闭环：训练补高频与推理纠低频对比及 WD-DCP 步长扫描图"
    >
      <defs>
        <marker id="arrW" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#163A70" />
        </marker>
        <marker id="arrT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F6B66" />
        </marker>
      </defs>

      <rect x="0" y="0" width="980" height="340" fill="#FFFFFF" />

      {/* ==================== TOP HALF: SYMMETRIC PRISM DIAGRAM ==================== */}
      <text x="20" y="22" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. 同一组 Haar 正交基的对称闭环：训练补高频 ⇄ 推理纠低频
      </text>

      {/* Left Wing: TRAINING */}
      <rect x="20" y="34" width="445" height="120" fill="#F8F7F4" stroke="#DEDAD0" strokeWidth="1" rx="2" />
      <text x="34" y="54" fontSize="11.2" fontWeight="700" fill="#163A70">
        训练端 · 专补高频（2 级正交 Haar + 4 向二进平移）
      </text>

      {/* Subband 2x2 matrix for Training */}
      <rect x="34" y="66" width="54" height="34" fill="#ECEAE4" stroke="#B8B3A6" strokeWidth="1" strokeDasharray="3 2" />
      <text x="61" y="81" textAnchor="middle" fontSize="10" fontWeight="700" fill="#7B8492" fontFamily="var(--font-mono)">LL</text>
      <text x="61" y="94" textAnchor="middle" fontSize="8.5" fill="#7B8492">显式剔除</text>

      <rect x="92" y="66" width="54" height="34" fill="#163A70" />
      <text x="119" y="81" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">HL</text>
      <text x="119" y="94" textAnchor="middle" fontSize="8.5" fill="#CBD5E1">垂直边缘</text>

      <rect x="34" y="104" width="54" height="34" fill="#163A70" />
      <text x="61" y="119" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">LH</text>
      <text x="61" y="132" textAnchor="middle" fontSize="8.5" fill="#CBD5E1">水平纹理</text>

      <rect x="92" y="104" width="54" height="34" fill="#0F6B66" />
      <text x="119" y="119" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">HH</text>
      <text x="119" y="132" textAnchor="middle" fontSize="8.5" fill="#D4F2EE">对角高频</text>

      <line x1="152" y1="102" x2="176" y2="102" stroke="#163A70" strokeWidth="1.4" markerEnd="url(#arrW)" />

      {/* Training formula & key points */}
      <text x="180" y="80" fontSize="9.3" fontWeight="700" fill="#14181F" fontFamily="var(--font-mono)">
        L = ‖ŷ−y‖₁ + (λ/4) Σ_{'{δ∈S₄}'} ‖W_HF(T_δ ŷ − T_δ y)‖₁
      </text>
      <text x="180" y="99" fontSize="9.4" fill="#334155">
        • 剔除 LL 规避双摄测光漂移，梯度聚焦 1/4–1/2 缺口
      </text>
      <text x="180" y="117" fontSize="9.4" fill="#334155">
        • 4 向循环平移推理零开销，消 1 px 移位敏感 (56.02)
      </text>
      <text x="180" y="135" fontSize="9.4" fontWeight="700" fill="#163A70">
        • 叠加 Muon（≥2D 正交 lr=5e-3）→ 独立 +0.15 dB
      </text>

      {/* Center Prism Connector */}
      <line x1="468" y1="94" x2="510" y2="94" stroke="#0F6B66" strokeWidth="1.6" markerEnd="url(#arrT)" />
      <text x="489" y="86" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#0F6B66">对称反转</text>

      {/* Right Wing: INFERENCE WD-DCP */}
      <rect x="515" y="34" width="445" height="120" fill="#F2F7F6" stroke="#C5DFDC" strokeWidth="1" rx="2" />
      <text x="529" y="54" fontSize="11.2" fontWeight="700" fill="#0F6B66">
        推理端 · 免训练 WD-DCP 仅纠低频（高频严格零改写）
      </text>

      {/* Subband 2x2 matrix for Inference */}
      <rect x="529" y="66" width="54" height="34" fill="#0F6B66" />
      <text x="556" y="81" textAnchor="middle" fontSize="10" fontWeight="700" fill="#FFFFFF" fontFamily="var(--font-mono)">Δ_LL</text>
      <text x="556" y="94" textAnchor="middle" fontSize="8.5" fill="#D4F2EE">保留修正</text>

      <rect x="587" y="66" width="54" height="34" fill="#FDF2F2" stroke="#E2B4B1" strokeWidth="1" strokeDasharray="3 2" />
      <text x="614" y="81" textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">α=0</text>
      <text x="614" y="94" textAnchor="middle" fontSize="8.2" fill="#B83227">HL 冻结</text>

      <rect x="529" y="104" width="54" height="34" fill="#FDF2F2" stroke="#E2B4B1" strokeWidth="1" strokeDasharray="3 2" />
      <text x="556" y="119" textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">α=0</text>
      <text x="556" y="132" textAnchor="middle" fontSize="8.2" fill="#B83227">LH 冻结</text>

      <rect x="587" y="104" width="54" height="34" fill="#FDF2F2" stroke="#E2B4B1" strokeWidth="1" strokeDasharray="3 2" />
      <text x="614" y="119" textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">α=0</text>
      <text x="614" y="132" textAnchor="middle" fontSize="8.2" fill="#B83227">HH 冻结</text>

      <line x1="647" y1="102" x2="670" y2="102" stroke="#0F6B66" strokeWidth="1.4" markerEnd="url(#arrT)" />

      {/* Inference formula & key points */}
      <text x="674" y="80" fontSize="9.3" fontWeight="700" fill="#14181F" fontFamily="var(--font-mono)">
        x_out = x̂ − IDWT([DWT(Δ)_LL, 0])  (η = 0.12)
      </text>
      <text x="674" y="99" fontSize="9.4" fill="#334155">
        • 单测高频子带增量严格 0.000000，不动一像素纹理
      </text>
      <text x="674" y="117" fontSize="9.4" fill="#334155">
        • +WD-DCP+TTA 达 34.46 dB · DISTS 0.1138 (−2.1%)
      </text>
      <text x="674" y="135" fontSize="9.3" fill="#926313" fontWeight="600">
        • 权衡：MUSIQ 56.02→55.44 (GT MANIQA 仅 0.3273)
      </text>

      {/* Horizontal divider */}
      <line x1="20" y1="168" x2="960" y2="168" stroke="#E6E2D8" strokeWidth="1" />
      <line x1="488" y1="176" x2="488" y2="332" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== BOTTOM LEFT: SINGLE LOSS VS DUAL SPLIT ==================== */}
      <text x="20" y="188" fontSize="12.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 结构抉择：损失端解耦 完胜 双路拆频（Haar 已饱和）
      </text>

      {BASIS_COMPARE.map((row, idx) => {
        const y = 204 + idx * 24;
        const x0 = 152;
        const maxW = 240;
        const bw = ((row.psnr - 33.5) / (34.4 - 33.5)) * maxW;
        const fill = row.highlight ? '#0F6B66' : row.neg ? '#B83227' : '#94A3B8';
        return (
          <g key={row.name}>
            <text
              x={x0 - 8}
              y={y + 12}
              textAnchor="end"
              fontSize="10"
              fontWeight={row.highlight || row.neg ? '700' : '500'}
              fill={row.neg ? '#B83227' : row.highlight ? '#0F6B66' : '#334155'}
            >
              {row.name}
            </text>
            <rect x={x0} y={y + 2} width={maxW} height="14" fill="#F4F2EC" rx="1.5" />
            <rect x={x0} y={y + 2} width={Math.max(8, bw)} height="14" fill={fill} rx="1.5" />
            <text
              x={x0 + bw + 6}
              y={y + 12}
              fontSize="10"
              fontWeight="700"
              fill={row.neg ? '#B83227' : row.highlight ? '#0F6B66' : '#334155'}
              fontFamily="var(--font-mono)"
            >
              {row.psnr.toFixed(2)} ({row.note})
            </text>
          </g>
        );
      })}

      {/* ==================== BOTTOM RIGHT: INTERACTIVE WD-DCP ETA SWEEP ==================== */}
      <text x="510" y="188" fontSize="12.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        C. WD-DCP 投影步长 η 平台扫描（点击切换工作点）
      </text>

      {/* Platform shading [0.10, 0.20] */}
      <rect
        x={xEta(0.10)}
        y={eY0}
        width={xEta(0.20) - xEta(0.10)}
        height={eH}
        fill="#0F6B66"
        fillOpacity="0.08"
      />
      <text x={xEta(0.15)} y={eY0 + 13} textAnchor="middle" fontSize="9" fontWeight="600" fill="#0F6B66">
        34.38–34.39 dB 稳健平台
      </text>

      {/* Y ticks */}
      {[34.31, 34.35, 34.39].map((v) => {
        const y = yPsnr(v);
        return (
          <g key={v}>
            <line x1={eX0} y1={y} x2={eX0 + eW} y2={y} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={eX0 - 7} y={y + 3.5} textAnchor="end" fontSize="9.5" fill="#7B8492" fontFamily="var(--font-mono)">
              {v.toFixed(2)}
            </text>
          </g>
        );
      })}

      <polyline points={sweepLine} fill="none" stroke="#163A70" strokeWidth="2.2" />

      {WDDCP_SWEEP.map((pt, i) => {
        const cx = xEta(pt.eta);
        const cy = yPsnr(pt.psnr);
        const isSel = i === selectedEtaIdx;
        return (
          <g
            key={pt.eta}
            onClick={() => setSelectedEtaIdx(i)}
            onMouseEnter={() => setSelectedEtaIdx(i)}
            style={{ cursor: 'pointer' }}
          >
            <circle
              cx={cx}
              cy={cy}
              r={isSel ? 6.5 : 4.2}
              fill={isSel ? '#0F6B66' : '#FFFFFF'}
              stroke={isSel ? '#FFFFFF' : '#163A70'}
              strokeWidth="2"
            />
            <text x={cx} y={eY0 + eH + 14} textAnchor="middle" fontSize="9.5" fill="#475569" fontFamily="var(--font-mono)">
              {pt.eta.toFixed(2)}
            </text>
          </g>
        );
      })}

      <line x1={eX0} y1={eY0 + eH} x2={eX0 + eW} y2={eY0 + eH} stroke="#14181F" strokeWidth="1" />

      {/* Interactive readout strip */}
      <text x="510" y="330" fontSize="9.8" fontWeight="600" fill="#163A70" fontFamily="var(--font-mono)">
        当前 η = {activePt.eta.toFixed(2)} · 单前向 PSNR-Y {activePt.psnr.toFixed(4)} dB · SSIM {activePt.ssim.toFixed(4)}
        {activePt.dists !== null ? ` · DISTS ${activePt.dists.toFixed(4)} · MUSIQ ${activePt.musiq?.toFixed(2)}` : ' · （后验灵敏度扫描点）'}
      </text>
    </svg>
  );
};
