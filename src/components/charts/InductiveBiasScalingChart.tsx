import React from 'react';
import { CAPACITY_CURVE, CAPACITY_VS_BIAS_CONTRAST } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const InductiveBiasScalingChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Right-bottom capacity saturation curve (5M -> 72.5M)
  const cx0 = 602;
  const cy0 = 248;
  const cw = 456;
  const ch = 104;
  const minP = 33.85;
  const maxP = 34.25;
  const toCX = (idx: number) => cx0 + 30 + (idx / (CAPACITY_CURVE.length - 1)) * (cw - 52);
  const toCY = (psnr: number) => cy0 + ch - ((psnr - minP) / (maxP - minP)) * ch;

  const capPath = CAPACITY_CURVE.map((d, i) =>
    `${i === 0 ? 'M' : 'L'} ${toCX(i).toFixed(1)} ${toCY(d.psnr).toFixed(1)}`
  ).join(' ');

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="保相位一步胜过四倍扩参：全分辨率 Stride-1 残差机制与容量饱和曲线"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="518" y1="22" x2="518" y2="398" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: FULL-RES STRIDE-1 + ZERO-INIT RESIDUAL ==================== */}
      <text x="28" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        核心机制：全分辨率 Stride-1 入口 + 零初始化残差
      </text>
      <text x="28" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        Bicubic 提供基础重建，网络在目标网格上直接学习空间残差修正
      </text>

      {/* Formula box */}
      <rect x="28" y="70" width="466" height="44" fill="#EFF6FF" stroke="#93C5FD" strokeWidth="1.1" rx="2" />
      <text x="261" y="97" textAnchor="middle" fill="#143A73" fontSize="15" fontWeight="800" fontFamily={F_MONO}>
        ŷ = Bicubic(y_LR) + f_θ(Bicubic(y_LR))
      </text>

      {/* Clean residual flow diagram */}
      <rect x="28" y="130" width="466" height="194" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1" rx="2" />

      {/* Input block */}
      <rect x="44" y="196" width="84" height="50" fill="#FFFFFF" stroke="#64748B" strokeWidth="1.3" rx="2" />
      <text x="86" y="217" textAnchor="middle" fill="#0F172A" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        输入 y_LR
      </text>
      <text x="86" y="235" textAnchor="middle" fill="#475569" fontSize="10.8" fontFamily={F_MONO}>
        Bicubic ×2
      </text>

      {/* Top identity skip path (31.73 dB floor) */}
      <path d="M 128 210 L 146 210 L 146 154 L 402 154 L 402 198" fill="none" stroke="#0D6E68" strokeWidth="2.2" />
      <rect x="192" y="140" width="164" height="26" fill="#F0FDFA" stroke="#5EEAD4" strokeWidth="1" rx="2" />
      <text x="274" y="157" textAnchor="middle" fill="#0D6E68" fontSize="11.5" fontWeight="800" fontFamily={F_SANS}>
        恒等底板 · 31.73 dB 起点
      </text>

      {/* Bottom residual branch: Stride-1 Conv -> U-Net -> Zero-Init Head */}
      <line x1="128" y1="226" x2="158" y2="226" stroke="#143A73" strokeWidth="2" />

      <rect x="158" y="196" width="104" height="60" fill="#143A73" rx="2" />
      <text x="210" y="219" textAnchor="middle" fill="#FFFFFF" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        Stride-1 入口
      </text>
      <text x="210" y="237" textAnchor="middle" fill="#DBEAFE" fontSize="10.5" fontFamily={F_MONO}>
        128² 全分辨率
      </text>
      <text x="210" y="251" textAnchor="middle" fill="#93C5FD" fontSize="10" fontWeight="700" fontFamily={F_SANS}>
        不丢亚像素相位
      </text>

      <line x1="262" y1="226" x2="282" y2="226" stroke="#143A73" strokeWidth="2" />

      <rect x="282" y="196" width="96" height="60" fill="#FFFFFF" stroke="#143A73" strokeWidth="1.5" rx="2" />
      <text x="330" y="219" textAnchor="middle" fill="#143A73" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        零初始化头
      </text>
      <text x="330" y="237" textAnchor="middle" fill="#475569" fontSize="10.5" fontFamily={F_MONO}>
        W_out = 0
      </text>
      <text x="330" y="251" textAnchor="middle" fill="#475569" fontSize="10" fontFamily={F_SANS}>
        第 0 步零跌落
      </text>

      <line x1="378" y1="226" x2="390" y2="226" stroke="#143A73" strokeWidth="2" />

      {/* Sum node */}
      <circle cx="402" cy="226" r="14" fill="#143A73" />
      <text x="402" y="231" textAnchor="middle" fill="#FFFFFF" fontSize="16" fontWeight="800" fontFamily={F_MONO}>
        +
      </text>
      <line x1="416" y1="226" x2="434" y2="226" stroke="#143A73" strokeWidth="2" />

      <rect x="434" y="204" width="48" height="44" fill="#0D6E68" rx="2" />
      <text x="458" y="231" textAnchor="middle" fill="#FFFFFF" fontSize="13.5" fontWeight="800" fontFamily={F_MONO}>
        ŷ
      </text>

      {/* Contrast note inside left box */}
      <text x="44" y="286" fill="#C42B22" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        对照旧版 Stride-2：首层直接空间减半，亚像素边界信息在入口即不可逆折损
      </text>
      <text x="44" y="306" fill="#334155" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        零初始化残差头消除冷启动崩塌（旧标准模型初期曾跌至 26.69 dB）
      </text>

      {/* Bottom left takeaway */}
      <rect x="28" y="340" width="466" height="60" fill="#FFFBEB" stroke="#F59E0B" strokeWidth="1" rx="2" />
      <text x="42" y="364" fill="#92400E" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        结构归纳偏置的直接实证：保相位一步，胜过四倍扩参
      </text>
      <text x="42" y="386" fill="#78350F" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        不增加参数量，仅取消入口下采样即得 +0.55 dB；单纯堆参数在有限数据上迅速饱和
      </text>

      {/* ==================== RIGHT PANEL: STRONGEST CONTRAST + SATURATION CURVE ==================== */}
      <text x="544" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        最强实验对照：结构改一步 vs 容量扩四倍
      </text>
      <text x="544" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        RealSR V3 ×2 受控实验 PSNR-Y 净收益（dB）
      </text>

      {/* Top 3 horizontal bars */}
      {CAPACITY_VS_BIAS_CONTRAST.map((item, idx) => {
        const y = 72 + idx * 46;
        const fill =
          item.kind === 'bias' ? '#143A73' : item.kind === 'scale' ? '#64748B' : '#94A3B8';
        const bw = (item.delta / 0.62) * 240;
        return (
          <g key={item.label}>
            <text x="544" y={y + 15} fill="#0F172A" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
              {item.label}
            </text>
            <text x="544" y={y + 32} fill="#64748B" fontSize="10.8" fontFamily={F_SANS}>
              {item.sub}
            </text>
            <rect x="786" y={y + 4} width="240" height="19" fill="#E2E8F0" rx="2" />
            <rect x="786" y={y + 4} width={bw} height="19" fill={fill} rx="2" />
            <text
              x="1034"
              y={y + 18}
              fill={item.kind === 'bias' ? '#143A73' : '#475569'}
              fontSize="13.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              +{item.delta.toFixed(2)}
            </text>
          </g>
        );
      })}

      {/* Divider */}
      <line x1="544" y1="216" x2="1092" y2="216" stroke="#CBD5E1" strokeWidth="1" />

      {/* Bottom capacity saturation curve */}
      <text x="544" y="236" fill="#0F172A" fontSize="13.5" fontWeight="800" fontFamily={F_SANS}>
        宽度扩容饱和曲线（b32 5M → b64 18.7M → b128 72.5M）
      </text>

      {[33.9, 34.0, 34.1, 34.2].map((tick) => {
        const y = toCY(tick);
        return (
          <g key={tick}>
            <line x1={cx0} y1={y} x2={cx0 + cw} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={cx0 - 8} y={y + 4} textAnchor="end" fill="#64748B" fontSize="11" fontFamily={F_MONO}>
              {tick.toFixed(1)}
            </text>
          </g>
        );
      })}

      <line x1={cx0} y1={cy0} x2={cx0} y2={cy0 + ch} stroke="#334155" strokeWidth="1.1" />
      <line x1={cx0} y1={cy0 + ch} x2={cx0 + cw} y2={cy0 + ch} stroke="#334155" strokeWidth="1.1" />

      {/* Saturation shaded zone b64 -> b128 */}
      <rect
        x={toCX(3)}
        y={cy0}
        width={toCX(4) - toCX(3)}
        height={ch}
        fill="#FEF3C7"
        opacity="0.6"
      />
      <text
        x={(toCX(3) + toCX(4)) / 2}
        y={cy0 + ch - 14}
        textAnchor="middle"
        fill="#92400E"
        fontSize="11"
        fontWeight="800"
        fontFamily={F_SANS}
      >
        3.9× 参数仅 +0.05 dB
      </text>

      <path d={capPath} fill="none" stroke="#143A73" strokeWidth="2.6" />
      {CAPACITY_CURVE.map((d, idx) => {
        const x = toCX(idx);
        const y = toCY(d.psnr);
        const isSweet = d.width === 'b64';
        const dy = idx === 2 ? 17 : -10;
        return (
          <g key={d.width}>
            <circle
              cx={x}
              cy={y}
              r={isSweet ? 5.5 : 4.2}
              fill={isSweet ? '#0D6E68' : '#143A73'}
              stroke="#FFFFFF"
              strokeWidth="1.5"
            />
            <text
              x={x}
              y={y + dy}
              textAnchor="middle"
              fill={isSweet ? '#0D6E68' : '#0F172A'}
              fontSize="11.5"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {d.psnr.toFixed(2)}
            </text>
            <text x={x} y={cy0 + ch + 18} textAnchor="middle" fill="#0F172A" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
              {d.width}
            </text>
            <text x={x} y={cy0 + ch + 34} textAnchor="middle" fill="#64748B" fontSize="10.5" fontFamily={F_MONO}>
              {d.params}
            </text>
          </g>
        );
      })}
    </svg>
  );
};
