import React from 'react';
import type { ChartId } from '../../data/slidesData';
import { DiagnosisProbeChart } from './DiagnosisProbeChart';
import { AttentionReceptiveFieldChart } from './AttentionReceptiveFieldChart';
import { HardwareAlignmentChart } from './HardwareAlignmentChart';
import { InductiveBiasScalingChart } from './InductiveBiasScalingChart';
import { SpaceFreqWaveletChart } from './SpaceFreqWaveletChart';
import { MambaOutChart } from './MambaOutChart';
import { LadderAndAblationChart } from './LadderAndAblationChart';
import { NegativeLedgerChart } from './NegativeLedgerChart';
import { CrossScaleChart } from './CrossScaleChart';
import { RooflineShapeChart } from './RooflineShapeChart';

export const CHART_CATALOG: Array<{
  id: ChartId;
  code: string;
  slideCode: string;
  title: string;
  caption: string;
}> = [
  {
    id: 'diagnosis_probes',
    code: 'Fig. 01',
    slideCode: '02',
    title: '物理诊断免训练探针：高频功率缺口 × 亚像素位移敏感度',
    caption: '1/64–1/8 中低频功率基本恢复，最高倍频程 1/4–1/2 功率比仅 0.436（a*=0.86）；0.3–0.4 px 位移显著压低 PSNR，且检测到 0.476 px 非平滑局部配准残差。',
  },
  {
    id: 'attention_receptive_field',
    code: 'Fig. 02',
    slideCode: '03',
    title: 'Attention is not all you need：多尺度感受野分工与深层 Attention 位置',
    caption: 'Convolution for Precision, Attention for Context：L1–L4 按 +2/+4/+8/+16 px 逐级扩张感受野，L3/L4 注意力两两交互减少 16× 与 256×；实测 5M U-Net (33.94) 反超 34M DiT-S (33.76)。',
  },
  {
    id: 'hardware_alignment',
    code: 'Fig. 03',
    slideCode: '04',
    title: '好的归纳偏置也是好的计算结构：吞吐、分层 MFU 与 1:2:4:4 通道分配',
    caption: 'WaveSR b64 实现 7.4× DiT 训练吞吐（233 vs 31.7 img/s）；严格区分 U-Net b128 (34.7% 硬件潜力)、DiT-S (30.8%) 与 WaveSR b64 (20.0% 交付折中)。',
  },
  {
    id: 'inductive_bias_scaling',
    code: 'Fig. 04',
    slideCode: '05',
    title: '保相位一步，胜过四倍扩参：Stride-1 零初始化残差与容量饱和曲线',
    caption: 'Stride-2 → Stride-1 不增参数即获 +0.55 dB；而 18.7M → 72.5M 参数翻四倍仅增 +0.05 dB，5M → 72.5M 也仅 +0.21 dB。',
  },
  {
    id: 'space_freq_wavelet',
    code: 'Fig. 05',
    slideCode: '06',
    title: 'Space to U-Net, Frequency to Haar：训练—推理对称结构与小波基对照',
    caption: '空间特征留单一 U-Net 联合学习，训练端 Haar 高频监督（剔除 LL）、推理端探索性 WD-DCP 冻结高频（0.000000）仅纠低频；单路 34.31 远胜双路拆网 33.85。',
  },
  {
    id: 'mamba_out',
    code: 'Fig. 06',
    slideCode: '07',
    title: 'Mamba Out!：《三体Ⅱ》蚂蚁爬墓碑拓扑 × 四组核心受控实验',
    caption: '1D 光栅将二维垂直邻域隔开整行 W；等 328k 样本 Mamba-S2 (31.68) 落后 U-Net (33.97) 达 −2.29 dB，喂至 1.54M (33.42) 仍输 0.59M 经典卷积 VDSR (33.68)。',
  },
  {
    id: 'ladder_and_ablation',
    code: 'Fig. 07',
    slideCode: '08',
    title: 'A-strict 七大基线分层阶梯榜 × 严格单因子受控消融',
    caption: '纯 U-Net 零预训练 (34.17) 已超 7 大重训基线；正式主结果 WaveSR (无投影+TTA) 达 34.41 dB（87/100 胜 SwinIR），探索性 +WD-DCP 达 34.46 dB。',
  },
  {
    id: 'cross_scale',
    code: 'Fig. A1',
    slideCode: 'A2',
    title: '附录 · RealSR ×2 / ×3 / ×4 跨尺度经验参考带与审慎证据边界',
    caption: '×2 (34.41) 稳落参考带、×4 (29.51) 贴边、×3 (31.13) 留 0.87 dB 余量；最佳 λ 呈 8→2→5 非单调漂移。',
  },
  {
    id: 'negative_ledger',
    code: 'Fig. A2',
    slideCode: 'A2',
    title: '附录 · 390 对实拍负面分支定量止损账本（生成式 / 拆网 / Mamba）',
    caption: '记录像素流匹配 (26.79)、潜空间流匹配 (28.36)、RealESRGAN (29.53) 与双路拆网 (33.85) 在同协议下的完整落差。',
  },
  {
    id: 'roofline_shape',
    code: 'Fig. A3',
    slideCode: 'A4',
    title: '附录 · RTX 4090 fwd+bwd 完整 Roofline 剖析与 1:2:4:4 参数分配',
    caption: '卷积与 DiT 均位于计算受限区（AI ≫ I★=164），展示 128 对齐 U-Net (34.7%) 验证卷积硬件利用潜力。',
  },
];

export const ChartRenderer: React.FC<{ chartId: ChartId; id?: string; className?: string }> = ({
  chartId,
  id,
  className,
}) => {
  switch (chartId) {
    case 'diagnosis_probes':
      return <DiagnosisProbeChart id={id} className={className} />;
    case 'attention_receptive_field':
      return <AttentionReceptiveFieldChart id={id} className={className} />;
    case 'hardware_alignment':
      return <HardwareAlignmentChart id={id} className={className} />;
    case 'inductive_bias_scaling':
      return <InductiveBiasScalingChart id={id} className={className} />;
    case 'space_freq_wavelet':
      return <SpaceFreqWaveletChart id={id} className={className} />;
    case 'mamba_out':
      return <MambaOutChart id={id} className={className} />;
    case 'ladder_and_ablation':
      return <LadderAndAblationChart id={id} className={className} />;
    case 'negative_ledger':
      return <NegativeLedgerChart id={id} className={className} />;
    case 'cross_scale':
      return <CrossScaleChart id={id} className={className} />;
    case 'roofline_shape':
      return <RooflineShapeChart id={id} className={className} />;
  }
};
