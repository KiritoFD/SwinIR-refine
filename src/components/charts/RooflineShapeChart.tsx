import React from 'react';
import { ROOFLINE_POINTS, UNET_SHAPE_COMPARE } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const RooflineShapeChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  // Left panel: RTX 4090 Roofline (log10 AI: 1 to 4.5, TFLOP/s: 0 to 70)
  const rx = 74;
  const ry = 76;
  const rw = 468;
  const rh = 248;
  const minLog = 1.0;
  const maxLog = 4.4;
  const maxTf = 70;
  const toX = (ai: number) => rx + ((Math.log10(ai) - minLog) / (maxLog - minLog)) * rw;
  const toY = (tf: number) => ry + rh - (Math.min(tf, maxTf) / maxTf) * rh;

  // Bandwidth slope: 1.008 TB/s => TF = AI * 1.008 / 1000
  const bwX1 = toX(10);
  const bwY1 = toY(10 * 1.008 / 1000);
  const bwX2 = toX(69.4); // reaches 70 TF at AI=69.4
  const bwY2 = toY(70);

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="RTX 4090 fwd+bwd Roofline 剖析与 1:2:4:4 通道分配"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="572" y1="22" x2="572" y2="398" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: ROOFLINE ==================== */}
      <text x="28" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        RTX 4090 fwd+bwd Roofline 剖析（峰值 165.2 TF · I★ = 164）
      </text>
      <text x="28" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        卷积与 DiT 均位于计算受限区（AI ≫ I★），GEMM 通道对齐决定 Tensor Core 利用率
      </text>

      {/* Compute-bound shaded region */}
      <rect x={toX(164)} y={ry} width={rx + rw - toX(164)} height={rh} fill="#F8FAFC" />

      {/* Horizontal grid */}
      {[0, 20, 40, 60].map((tf) => {
        const y = toY(tf);
        return (
          <g key={tf}>
            <line x1={rx} y1={y} x2={rx + rw} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={rx - 10} y={y + 4} textAnchor="end" fill="#64748B" fontSize="11.5" fontFamily={F_MONO}>
              {tf}
            </text>
          </g>
        );
      })}
      <text x={rx - 44} y={ry - 8} fill="#475569" fontSize="11" fontWeight="700" fontFamily={F_SANS}>
        实测 TFLOP/s
      </text>

      {/* Vertical ticks */}
      {[10, 100, 1000, 10000].map((ai) => {
        const x = toX(ai);
        return (
          <g key={ai}>
            <line x1={x} y1={ry} x2={x} y2={ry + rh} stroke="#F1F5F9" strokeWidth="1" />
            <text x={x} y={ry + rh + 19} textAnchor="middle" fill="#475569" fontSize="11" fontFamily={F_MONO}>
              {ai}
            </text>
          </g>
        );
      })}
      <text x={rx + rw / 2} y={ry + rh + 38} textAnchor="middle" fill="#475569" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        算术强度 AI（FLOP / Byte，对数坐标）
      </text>

      {/* Ridge line I* = 164 */}
      <line x1={toX(164)} y1={ry} x2={toX(164)} y2={ry + rh} stroke="#0D6E68" strokeWidth="1.4" strokeDasharray="5 4" />
      <text x={toX(164) + 6} y={ry + 16} fill="#0D6E68" fontSize="11" fontWeight="800" fontFamily={F_MONO}>
        拐点 I★ = 164 (计算受限区 →)
      </text>

      {/* Bandwidth slope */}
      <line x1={bwX1} y1={bwY1} x2={bwX2} y2={bwY2} stroke="#94A3B8" strokeWidth="2" />

      {/* Data points */}
      {ROOFLINE_POINTS.map((pt) => {
        const cx = toX(pt.ai);
        const cy = toY(pt.tflops);
        const col =
          pt.group === 'unet_wide'
            ? '#143A73'
            : pt.group === 'dit'
            ? '#C42B22'
            : pt.group === 'delivery'
            ? '#0D6E68'
            : '#64748B';
        const dx = -12;
        const dy = pt.group === 'unet_wide' ? -14 : pt.group === 'dit' ? 18 : pt.group === 'delivery' ? -4 : -4;
        return (
          <g key={pt.short}>
            <circle cx={cx} cy={cy} r="6.5" fill={col} stroke="#FFFFFF" strokeWidth="1.8" />
            <text x={cx + dx} y={cy + dy} textAnchor="end" fill={col} fontSize="12" fontWeight="800" fontFamily={F_SANS}>
              {pt.short} · {pt.mfu.toFixed(1)}%
            </text>
            <text x={cx + dx} y={cy + dy + 15} textAnchor="end" fill="#475569" fontSize="10.5" fontFamily={F_MONO}>
              {pt.tflops.toFixed(1)} TF · {pt.note}
            </text>
          </g>
        );
      })}

      <line x1={rx} y1={ry} x2={rx} y2={ry + rh} stroke="#334155" strokeWidth="1.2" />
      <line x1={rx} y1={ry + rh} x2={rx + rw} y2={ry + rh} stroke="#334155" strokeWidth="1.2" />

      {/* ==================== RIGHT PANEL: CHANNEL SHAPE ==================== */}
      <text x="598" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        1:2:4:4 通道分配（64 / 128 / 256 / 256）
      </text>
      <text x="598" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        消除旧 1:1:2:8 在 16² 瓶颈层堆砌 91.4% 参数的结构浪费
      </text>

      {UNET_SHAPE_COMPARE.map((row, idx) => {
        const y = 84 + idx * 66;
        const x0 = 708;
        const maxBar = 290;
        const oldW = Math.max(4, (row.old1128 / 100) * maxBar);
        const newW = Math.max(8, (row.opt1244 / 100) * maxBar);
        return (
          <g key={row.level}>
            <text x="598" y={y + 18} fill="#0F172A" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
              {row.level}
            </text>
            <text x="598" y={y + 36} fill="#0D6E68" fontSize="11" fontWeight="700" fontFamily={F_MONO}>
              FLOPs {row.flopsPct}%
            </text>
            <rect x={x0} y={y + 4} width={oldW} height="15" fill="#94A3B8" rx="1.5" />
            <text x={x0 + oldW + 8} y={y + 16} fill="#64748B" fontSize="11.5" fontFamily={F_MONO}>
              旧 {row.old1128.toFixed(1)}%
            </text>
            <rect x={x0} y={y + 24} width={newW} height="17" fill="#143A73" rx="1.5" />
            <text x={x0 + newW + 8} y={y + 37} fill="#143A73" fontSize="12" fontWeight="800" fontFamily={F_MONO}>
              新 {row.opt1244.toFixed(1)}%
            </text>
          </g>
        );
      })}

      <rect x="598" y="352" width="494" height="48" fill="#EFF6FF" stroke="#93C5FD" strokeWidth="1" rx="2" />
      <text x="612" y="373" fill="#143A73" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
        好的归纳偏置同样构造出好的硬件计算结构
      </text>
      <text x="612" y="391" fill="#1E3A8A" fontSize="11.2" fontFamily={F_SANS}>
        b128 (34.7% MFU) 验证卷积硬件潜力；b64 (20.0% MFU, 233 img/s) 为实际交付点
      </text>
    </svg>
  );
};
