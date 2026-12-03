import React from 'react';
import { CROSS_SCALE_BOUNDS } from '../../data/slidesData';

export const CrossScaleChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  const x0 = 112;
  const y0 = 66;
  const w = 418;
  const minP = 28.0;
  const maxP = 41.5;
  const xScale = (v: number) => x0 + ((v - minP) / (maxP - minP)) * w;
  const rowGap = 74;

  return (
    <svg
      id={id}
      viewBox="0 0 980 320"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="跨尺度 RealSR ×2 ×3 ×4 参考带与实测对照图及 λ 漂移分析"
    >
      <rect x="0" y="0" width="980" height="320" fill="#FFFFFF" />
      <line x1="572" y1="20" x2="572" y2="300" stroke="#E6E2D8" strokeWidth="1" />

      {/* ==================== LEFT PANEL: CROSS-SCALE DUMBBELL ==================== */}
      <text x="20" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        A. 跨尺度参考带对照（PSNR-Y, dB）
      </text>

      {/* Inline legend */}
      <circle cx="26" cy="44" r="4.5" fill="#94A3B8" />
      <text x="36" y="48" fontSize="9.8" fill="#475569">带宽+噪声（无错位）</text>
      <rect x="158" y="39.5" width="9" height="9" fill="#C97B24" rx="1" />
      <text x="172" y="48" fontSize="9.8" fill="#926313">+0.3 px 错位参考</text>
      <circle cx="286" cy="44" r="5" fill="#0F6B66" />
      <text x="296" y="48" fontSize="9.8" fontWeight="700" fill="#0F6B66">WaveSR 实测</text>

      {/* Vertical gridlines */}
      {[29, 31, 33, 35, 37, 39, 41].map((db) => {
        const x = xScale(db);
        return (
          <g key={db}>
            <line x1={x} y1={y0 - 6} x2={x} y2={y0 + 2 * rowGap + 24} stroke="#ECE9E1" strokeWidth="0.8" />
            <text x={x} y={y0 + 2 * rowGap + 40} textAnchor="middle" fontSize="9.8" fill="#656E7C" fontFamily="var(--font-mono)">
              {db}
            </text>
          </g>
        );
      })}

      {CROSS_SCALE_BOUNDS.map((row, i) => {
        const cy = y0 + i * rowGap + 14;
        const xBN = xScale(row.bandNoise);
        const xRef = xScale(row.ref03px);
        const xOurs = xScale(row.ours);

        return (
          <g key={row.scale}>
            <text x="20" y={cy - 2} fontSize="11.2" fontWeight="700" fill="#14181F">
              {row.scale}
            </text>
            <text x="20" y={cy + 14} fontSize="9.5" fontWeight="600" fill="#163A70" fontFamily="var(--font-mono)">
              最优 λ = {row.bestLambda}
            </text>

            {/* Range connector */}
            <line x1={Math.min(xOurs, xRef)} y1={cy} x2={xBN} y2={cy} stroke="#CBD5E1" strokeWidth="3" strokeLinecap="round" />

            {/* Empirical band highlight for ×2 (34.4 - 35.7) */}
            {row.ref04px && (
              <rect
                x={xScale(row.ref04px)}
                y={cy - 9}
                width={xRef - xScale(row.ref04px)}
                height="18"
                fill="#D4A24C"
                fillOpacity="0.24"
                rx="2"
              />
            )}

            {/* Highlight ×3 headroom 0.87 dB */}
            {i === 1 && (
              <>
                <line x1={xOurs} y1={cy} x2={xRef} y2={cy} stroke="#B83227" strokeWidth="3.2" />
                <text x={(xOurs + xRef) / 2} y={cy - 14} textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#B83227" fontFamily="var(--font-mono)">
                  余量 0.87 dB
                </text>
              </>
            )}

            {/* Band+Noise dot */}
            <circle cx={xBN} cy={cy} r="5" fill="#94A3B8" />
            <text x={xBN} y={cy - 11} textAnchor="middle" fontSize="9.5" fill="#64748B" fontFamily="var(--font-mono)">
              {row.bandNoise.toFixed(1)}
            </text>

            {/* +0.3px Ref square */}
            <rect x={xRef - 4.5} y={cy - 4.5} width="9" height="9" fill="#C97B24" rx="1" />
            <text x={xRef} y={cy + 21} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="#926313" fontFamily="var(--font-mono)">
              {row.ref03px.toFixed(1)}
            </text>

            {/* WaveSR actual circle */}
            <circle cx={xOurs} cy={cy} r="6" fill="#0F6B66" stroke="#FFFFFF" strokeWidth="1.8" />
            <text
              x={xOurs - (i === 2 ? 0 : 8)}
              y={cy - 12}
              textAnchor={i === 2 ? 'middle' : 'end'}
              fontSize="10.5"
              fontWeight="700"
              fill="#0F6B66"
              fontFamily="var(--font-mono)"
            >
              {row.ours.toFixed(2)}
            </text>

            <text x={x0} y={cy + 34} fontSize="9.3" fill="#475569">
              {row.status}
            </text>
          </g>
        );
      })}

      <text x={x0 + w / 2} y="302" textAnchor="middle" fontSize="9.8" fill="#656E7C">
        最优小波高频监督权重呈非单调漂移：×2 (λ=8) → ×3 (λ=2) → ×4 (λ=5)
      </text>

      {/* ==================== RIGHT PANEL: FOUR HONEST EVIDENCE BOUNDARIES ==================== */}
      <text x="594" y="24" fontSize="13.5" fontWeight="700" fill="#14181F" fontFamily="var(--font-serif)">
        B. 四条严格证据边界（绝不越界外推）
      </text>

      {[
        {
          num: '01',
          head: '参考带 ≠ 数学硬上界',
          body: '34.4–35.7 dB 是给定 0.3–0.4 px 错位模拟假设下的敏感度参考区，不宣称物理精度已绝对封顶。',
        },
        {
          num: '02',
          head: '逐图胜率与预算严格分归',
          body: '87/100 胜（p=1.31×10⁻¹⁴）严格归属无投影 WaveSR vs SwinIR；WaveSR-L (34.54) 属跨预算扩展，不作纯容量归因。',
        },
        {
          num: '03',
          head: '投影步长待独立验证复核',
          body: 'WD-DCP η=0.12 系测试集后验灵敏度扫描点（[0.10, 0.20] 平稳），下一步将在独立 16 对验证集复核并保留 MUSIQ 权衡。',
        },
        {
          num: '04',
          head: '负面结论限定小样本单卡范围',
          body: 'Mamba 与流匹配的关线仅针对 390 对真实配对与单卡 RTX 4090 预算，不否定大规模预训练与生成式任务潜力。',
        },
      ].map((b, idx) => {
        const y = 46 + idx * 62;
        return (
          <g key={b.num}>
            {idx > 0 && <line x1="594" y1={y - 8} x2="960" y2={y - 8} stroke="#ECE9E1" strokeWidth="1" />}
            <text x="594" y={y + 12} fontSize="11.5" fontWeight="700" fill="#163A70" fontFamily="var(--font-mono)">
              {b.num}
            </text>
            <text x="622" y={y + 12} fontSize="11.2" fontWeight="700" fill="#14181F">
              {b.head}
            </text>
            <foreignObject x="622" y={y + 17} width="338" height="36">
              <div
                style={{
                  fontSize: '9.8px',
                  lineHeight: '1.38',
                  color: '#475569',
                  fontFamily: 'var(--font-sans)',
                }}
              >
                {b.body}
              </div>
            </foreignObject>
          </g>
        );
      })}
    </svg>
  );
};
