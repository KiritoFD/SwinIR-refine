import React from 'react';
import { CONTROLLED_ABLATIONS, OFFICIAL_LADDER } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const LadderAndAblationChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Left panel: Stratified official ladder (excluding Bicubic floor bar to maximize 33.4–34.6 visual resolution; show Bicubic as footnote)
  const rows = OFFICIAL_LADDER.filter((r) => r.tier !== 'floor');
  const minP = 33.4;
  const maxP = 34.62;
  const bx = 214;
  const bw = 344;
  const toW = (v: number) => Math.max(8, ((v - minP) / (maxP - minP)) * bw);

  // Right panel: Controlled single-factor ablations
  const ax = 838;
  const aw = 186;
  const toAW = (d: number) => (d / 0.6) * aw;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="七大基线重训分层阶梯榜与严格单因子受控消融"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="646" y1="20" x2="646" y2="402" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: STRATIFIED A-STRICT LADDER ==================== */}
      <text x="24" y="30" fill="#143A73" fontSize="15" fontWeight="800" fontFamily={F_SANS}>
        A-strict 100 对全图分层榜（+TTA PSNR-Y, dB）
      </text>
      <text x="24" y="48" fill="#475569" fontSize="11.5" fontFamily={F_SANS}>
        Bicubic 地板 31.73 dB · 明确区分零预训练纯 U-Net、正式主结果与探索性投影
      </text>

      {/* SwinIR 34.02 vertical reference line */}
      <line
        x1={bx + toW(34.02)}
        y1="58"
        x2={bx + toW(34.02)}
        y2="372"
        stroke="#94A3B8"
        strokeWidth="1.1"
        strokeDasharray="4 3"
      />

      {rows.map((r, idx) => {
        const y = 62 + idx * 28.5;
        const val = r.psnrTta ?? r.psnrRaw;
        const w = toW(val);
        const isPrimary = r.tier === 'primary';
        const isExp = r.tier === 'exploratory';
        const isUnet = r.tier === 'unet';
        const isExt = r.tier === 'extended';

        const fill = isPrimary
          ? '#143A73'
          : isExp
          ? '#0D6E68'
          : isUnet
          ? '#0F766E'
          : isExt
          ? '#475569'
          : '#94A3B8';

        const textCol = isPrimary
          ? '#143A73'
          : isExp || isUnet
          ? '#0D6E68'
          : '#334155';

        return (
          <g key={r.name}>
            {isPrimary && (
              <rect x="20" y={y - 3} width="612" height="25" fill="#EFF6FF" rx="2" />
            )}
            <text
              x="26"
              y={y + 13}
              fill={textCol}
              fontSize={isPrimary ? '12' : '11.5'}
              fontWeight={isPrimary || isUnet || isExp ? '800' : '600'}
              fontFamily={F_SANS}
            >
              {r.name}
            </text>
            <rect x={bx} y={y + 1} width={bw} height="15" fill="#F1F5F9" rx="1.5" />
            <rect x={bx} y={y + 1} width={w} height="15" fill={fill} rx="1.5" />
            <text
              x={bx + bw + 8}
              y={y + 13}
              fill={textCol}
              fontSize={isPrimary ? '12.5' : '11.5'}
              fontWeight={isPrimary || isUnet || isExp ? '800' : '700'}
              fontFamily={F_MONO}
            >
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Bottom stratification legend */}
      <text x="24" y="390" fill="#143A73" fontSize="11" fontWeight="700" fontFamily={F_SANS}>
        ★ 正式主结果：WaveSR (无投影+TTA) 34.41 dB，87/100 胜 SwinIR (p = 1.31×10⁻¹⁴)
      </text>
      <text x="24" y="406" fill="#64748B" fontSize="10.2" fontFamily={F_SANS}>
        * 含 3.2M 退化预训练 · † 早停实测 · § 推理低频一致投影扩展 (η=0.12) · ‡ 41.2M 跨预算参考
      </text>

      {/* ==================== RIGHT PANEL: SINGLE-FACTOR CONTROLLED ABLATIONS ==================== */}
      <text x="668" y="30" fill="#143A73" fontSize="15" fontWeight="800" fontFamily={F_SANS}>
        单因子受控消融（核心结构 vs 训练技巧）
      </text>
      <text x="668" y="48" fill="#475569" fontSize="11.5" fontFamily={F_SANS}>
        每项仅来自对应单一控制组，严禁跨基线直接相加
      </text>

      {CONTROLLED_ABLATIONS.map((ab, idx) => {
        const y = 66 + idx * 36;
        const w = Math.max(8, toAW(ab.delta));
        const fill =
          ab.kind === 'core'
            ? '#143A73'
            : ab.kind === 'freq'
            ? '#0D6E68'
            : ab.kind === 'exp'
            ? '#B45309'
            : ab.kind === 'cap'
            ? '#94A3B8'
            : '#64748B';

        return (
          <g key={ab.factor}>
            <text x="668" y={y + 13} fill="#0F172A" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
              {ab.factor}
            </text>
            <text x="668" y={y + 28} fill="#64748B" fontSize="10.5" fontWeight="600" fontFamily={F_SANS}>
              {ab.role}
            </text>
            <rect x={ax} y={y + 6} width={aw} height="16" fill="#E2E8F0" rx="1.5" />
            <rect x={ax} y={y + 6} width={w} height="16" fill={fill} rx="1.5" />
            <text
              x={ax + aw + 8}
              y={y + 19}
              fill={fill}
              fontSize="12.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              +{ab.delta.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Bottom caution note */}
      <rect x="668" y="356" width="428" height="46" fill="#FFFBEB" stroke="#F59E0B" strokeWidth="1" rx="2" />
      <text x="680" y="376" fill="#92400E" fontSize="11.5" fontWeight="800" fontFamily={F_SANS}>
        消融纪律：区分“核心方法（Stride-1 / Haar）”与“通用技巧”
      </text>
      <text x="680" y="394" fill="#78350F" fontSize="10.8" fontWeight="600" fontFamily={F_SANS}>
        Muon、TTA、BSRGAN 预训练与 4 向平移均按各自独立对照诚实汇报，不夸大贡献
      </text>
    </svg>
  );
};
