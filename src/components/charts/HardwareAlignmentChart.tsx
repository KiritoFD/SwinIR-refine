import React from 'react';
import { MFU_SEPARATED_CONFIGS, UNET_SHAPE_COMPARE } from '../../data/slidesData';

const F_SANS = "'HarmonyOS Sans SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif";
const F_MONO = "'JetBrains Mono', 'Consolas', monospace";

export const HardwareAlignmentChart: React.FC<{ id?: string; className?: string }> = ({
  id,
  className = '',
}) => {
  const maxTp = 250;
  const tpBarW = 240;

  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`block select-none ${className}`}
      role="img"
      aria-label="好的归纳偏置也是好的计算结构：吞吐优势、分层 MFU 辅助证据与 1:2:4:4 通道分配"
    >
      <rect width="1120" height="420" fill="#FFFFFF" />
      <line x1="564" y1="22" x2="564" y2="398" stroke="#E2E8F0" strokeWidth="1.2" />

      {/* ==================== LEFT PANEL: THROUGHPUT + STRICTLY SEPARATED MFU ==================== */}
      <text x="28" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        端到端训练吞吐（RTX 4090 实测）与分层 MFU 证据
      </text>
      <text x="28" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        任务匹配首先带来 7.4× 实际训练吞吐；MFU 作为辅助证据严格区分 b128 与 b64
      </text>

      {/* Top box: Throughput 7.4x */}
      <rect x="28" y="68" width="514" height="122" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1" rx="2" />
      <text x="42" y="90" fill="#0F172A" fontSize="13" fontWeight="800" fontFamily={F_SANS}>
        1. 实际计算收益：训练吞吐与单图计算量
      </text>

      {/* WaveSR b64 throughput bar */}
      <text x="42" y="122" fill="#0D6E68" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        WaveSR b64 (18.7M)
      </text>
      <rect x="192" y="108" width={tpBarW} height="20" fill="#E2E8F0" rx="2" />
      <rect x="192" y="108" width={(233 / maxTp) * tpBarW} height="20" fill="#0D6E68" rx="2" />
      <text x="440" y="122" fill="#0D6E68" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
        233 img/s
      </text>
      <text x="192" y="140" fill="#475569" fontSize="10.8" fontFamily={F_MONO}>
        141.6 GFLOP/img · 吞吐快 7.4× · 算量仅 1/11
      </text>

      {/* DiT-S throughput bar */}
      <text x="42" y="168" fill="#C42B22" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        DiT-S (34M)
      </text>
      <rect x="192" y="154" width={tpBarW} height="20" fill="#E2E8F0" rx="2" />
      <rect x="192" y="154" width={(31.7 / maxTp) * tpBarW} height="20" fill="#C42B22" rx="2" />
      <text x="440" y="168" fill="#C42B22" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
        31.7 img/s
      </text>
      <text x="192" y="185" fill="#475569" fontSize="10.8" fontFamily={F_MONO}>
        1,604.6 GFLOP/img · 高分辨率全局注意负担重
      </text>

      {/* Bottom box: Strictly separated MFU configurations */}
      <rect x="28" y="204" width="514" height="196" fill="#FFFFFF" stroke="#CBD5E1" strokeWidth="1" rx="2" />
      <text x="42" y="226" fill="#143A73" fontSize="13" fontWeight="800" fontFamily={F_SANS}>
        2. 辅助证据：严格区分三组配置的硬件利用率（fwd+bwd MFU）
      </text>

      {MFU_SEPARATED_CONFIGS.map((cfg, idx) => {
        const y = 242 + idx * 48;
        const barCol =
          cfg.kind === 'potential' ? '#143A73' : cfg.kind === 'dit' ? '#C42B22' : '#0D6E68';
        const bw = (cfg.mfu / 40) * 188;
        return (
          <g key={cfg.name}>
            <text x="42" y={y + 15} fill="#0F172A" fontSize="12" fontWeight="800" fontFamily={F_SANS}>
              {cfg.name}
            </text>
            <text x="42" y={y + 32} fill="#475569" fontSize="11" fontFamily={F_SANS}>
              {cfg.purpose}
            </text>
            <rect x="282" y={y + 4} width="188" height="16" fill="#E2E8F0" rx="2" />
            <rect x="282" y={y + 4} width={bw} height="16" fill={barCol} rx="2" />
            <text x="478" y={y + 17} fill={barCol} fontSize="13" fontWeight="800" fontFamily={F_MONO}>
              {cfg.mfu.toFixed(1)}%
            </text>
          </g>
        );
      })}

      <text x="42" y="391" fill="#143A73" fontSize="11.2" fontWeight="700" fontFamily={F_SANS}>
        结论：卷积架构经通道对齐同样可吃满 Tensor Core；绝不混用 b128 MFU 与 b64 交付吞吐
      </text>

      {/* ==================== RIGHT PANEL: 1:2:4:4 CHANNEL ALLOCATION ==================== */}
      <text x="588" y="34" fill="#143A73" fontSize="15.5" fontWeight="800" fontFamily={F_SANS}>
        1:2:4:4 通道分配：消除低分辨率瓶颈参数堆砌
      </text>
      <text x="588" y="54" fill="#475569" fontSize="12" fontFamily={F_SANS}>
        通道 64 / 128 / 256 / 256（L4 瓶颈封顶 256）· L1–L3 计算量各稳 30.8%
      </text>

      {/* Legend */}
      <rect x="588" y="68" width="12" height="12" fill="#94A3B8" rx="1.5" />
      <text x="606" y="78" fill="#475569" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        旧 1:1:2:8 参数占比（91.4% 挤在 L4）
      </text>
      <rect x="836" y="68" width="12" height="12" fill="#143A73" rx="1.5" />
      <text x="854" y="78" fill="#143A73" fontSize="11.5" fontWeight="700" fontFamily={F_SANS}>
        新 1:2:4:4 参数占比
      </text>

      {/* Paired horizontal bar chart across L1..L4 */}
      {UNET_SHAPE_COMPARE.map((row, idx) => {
        const y = 98 + idx * 62;
        const x0 = 752;
        const maxBar = 250;
        const oldW = Math.max(4, (row.old1128 / 100) * maxBar);
        const newW = Math.max(8, (row.opt1244 / 100) * maxBar);

        return (
          <g key={row.level}>
            <text x="588" y={y + 17} fill="#0F172A" fontSize="12.5" fontWeight="800" fontFamily={F_MONO}>
              {row.level}
            </text>
            <text x="588" y={y + 36} fill="#0D6E68" fontSize="10.8" fontWeight="700" fontFamily={F_MONO}>
              C={row.channels} · {row.flopsPct}% FLOPs
            </text>

            {/* Old 1:1:2:8 */}
            <rect x={x0} y={y + 4} width={oldW} height="15" fill="#94A3B8" rx="1.5" />
            <text
              x={x0 + oldW + 8}
              y={y + 15}
              fill={row.old1128 > 50 ? '#C42B22' : '#64748B'}
              fontSize="11.5"
              fontWeight={row.old1128 > 50 ? '800' : '600'}
              fontFamily={F_MONO}
            >
              {row.old1128.toFixed(1)}%
            </text>

            {/* New 1:2:4:4 */}
            <rect x={x0} y={y + 24} width={newW} height="17" fill="#143A73" rx="1.5" />
            <text
              x={x0 + newW + 8}
              y={y + 37}
              fill="#143A73"
              fontSize="12"
              fontWeight="800"
              fontFamily={F_MONO}
            >
              {row.opt1244.toFixed(1)}%
            </text>

            <line x1="588" y1={y + 52} x2="1092" y2={y + 52} stroke="#F1F5F9" strokeWidth="1" />
          </g>
        );
      })}

      {/* Bottom hardware synthesis note */}
      <rect x="588" y="352" width="504" height="48" fill="#F0FDFA" stroke="#5EEAD4" strokeWidth="1" rx="2" />
      <text x="602" y="372" fill="#0D6E68" fontSize="12.5" fontWeight="800" fontFamily={F_SANS}>
        任务与硬件双重对齐：浅层空间算力足、深层瓶颈不臃肿
      </text>
      <text x="602" y="391" fill="#115E59" fontSize="11.5" fontWeight="600" fontFamily={F_SANS}>
        按 c_l·s_l = 8192 解析配比，L1–L3 各占 30.8% 计算量，L4 封顶 256 控参
      </text>
    </svg>
  );
};
