import React from 'react';
import type { ChartId } from '../../data/slidesData';
import { SpectralGapChart } from './SpectralGapChart';
import { ShiftWallsChart } from './ShiftWallsChart';
import { DitVsUnetChart } from './DitVsUnetChart';
import { RooflineShapeChart } from './RooflineShapeChart';
import { WaveletTrainChart } from './WaveletTrainChart';
import { WddcpInferChart } from './WddcpInferChart';
import { OfficialLadderChart } from './OfficialLadderChart';
import { AblationCapacityChart } from './AblationCapacityChart';
import { MambaTopologyChart } from './MambaTopologyChart';
import { NegativeLedgerChart } from './NegativeLedgerChart';
import { CrossScaleChart } from './CrossScaleChart';

export const CHART_CATALOG: Array<{
  id: ChartId;
  code: string;
  slideCode: string;
  title: string;
  caption: string;
}> = [
  {
    id: 'spectral_gap',
    code: 'Fig. 01',
    slideCode: '02',
    title: '径向功率谱倍频程缺口 × 分区域纹理回归增益',
    caption: '1/64–1/8 均 ≥1.007；唯一缺口锁死 1/4–1/2 最高倍频程（0.436），且纹理最优线性增益 a* = 0.86 < 1。',
  },
  {
    id: 'shift_walls',
    code: 'Fig. 02',
    slideCode: '03',
    title: '免训练三墙误差分解 × 4×4 / 8×8 网格斑块错位检验',
    caption: '相机噪底 49.05 dB 远非墙；0.3–0.4 px 错位压低参考带至 34.4–35.7 dB，8×8 网格残差反升至 0.476 px（27.3×）。',
  },
  {
    id: 'dit_vs_unet',
    code: 'Fig. 03',
    slideCode: '04',
    title: 'Attention is not all you need：DiT 全局注意 vs WaveSR Stride-1 分工',
    caption: '超分受局部 PSF 约束不需要全图 4096-token n² 注意力；浅层 Stride-1 卷积守相位（+0.55 dB），深层再开自注意力。',
  },
  {
    id: 'roofline_shape',
    code: 'Fig. 04',
    slideCode: '05',
    title: 'RTX 4090 Roofline 统一口径算效 × 1:2:4:4 通道解析推导',
    caption: '高 MFU 就是高效率：U-Net b128 MFU 34.7% > DiT-S 30.8%；交付 b64 单图算量 1/11、吞吐快 7.4×，前三层各稳 30.8%。',
  },
  {
    id: 'wavelet_train',
    code: 'Fig. 05',
    slideCode: '06',
    title: '训练端 Haar 高频子带闭环 × 损失解耦与小波基对照',
    caption: '2 级 Haar 高频（剔除 LL）+ 4 向循环平移 + Muon（+0.15 dB）；分频留损失端（34.31）大胜双路拆网（33.85）。',
  },
  {
    id: 'wddcp_infer',
    code: 'Fig. 06',
    slideCode: '07',
    title: '推理端 WD-DCP 零高频改写数据流 × η 步长扫描与感知权衡',
    caption: '单测高频增量严格 0.000000，仅按 η=0.12 纠低频；+TTA 达 34.46 dB、DISTS 降 2.1%，如实呈现 MUSIQ 与 GT MANIQA 偏置。',
  },
  {
    id: 'official_ladder',
    code: 'Fig. 07',
    slideCode: '08',
    title: 'A-strict 12 组全图阶梯榜 × 同 1.28M 预算单卡工时对比',
    caption: '纯 U-Net（34.17, 1.6 h）已超 7 大外部重训基线；WaveSR 34.46 dB 登顶，无投影 87/100 胜 SwinIR，快约 25×。',
  },
  {
    id: 'ablation_capacity',
    code: 'Fig. 08',
    slideCode: '09',
    title: '单一控制组可溯源消融阶梯 × 通道扩容精度饱和 vs 4090 MFU',
    caption: 'Stride-1 保相位（+0.55 dB）为四倍扩参（+0.05 dB）的 11 倍杠杆；b64→b128 MFU 升至 34.7% 但精度已躺平。',
  },
  {
    id: 'mamba_topology',
    code: 'Fig. 09',
    slideCode: '10',
    title: 'Mamba Out!《三体Ⅱ》蚂蚁爬墓碑拓扑 × 8 组视觉 Mamba 受控矩阵',
    caption: '1D 光栅将垂直近邻拉隔一整行 W；等 328k 落后 −2.28 dB，4.7× 样本仍输 0.59M VDSR，官核 MFU ≥3.6%。',
  },
  {
    id: 'negative_ledger',
    code: 'Fig. 10',
    slideCode: '11',
    title: '390 对实拍负面分支定量止损账本（生成式流匹配 / GAN / 拆网）',
    caption: '流匹配三路（26.79–31.07）与 RealESRGAN（29.53, 平坦区噪放 18.8×）均低于 Bicubic 地板，果断止损。',
  },
  {
    id: 'cross_scale',
    code: 'Fig. 11',
    slideCode: '12',
    title: '跨尺度（×2 / ×3 / ×4）参考带对照 × 四条审慎证据红线',
    caption: '×2 落带、×4 贴边、×3 留 0.87 dB 优化余量且最佳 λ 呈 8→2→5 非单调漂移；明确四条绝不越界的证据红线。',
  },
];

export const ChartRenderer: React.FC<{ chartId: ChartId; id?: string; className?: string }> = ({
  chartId,
  id,
  className,
}) => {
  switch (chartId) {
    case 'spectral_gap':
      return <SpectralGapChart id={id} className={className} />;
    case 'shift_walls':
      return <ShiftWallsChart id={id} className={className} />;
    case 'dit_vs_unet':
      return <DitVsUnetChart id={id} className={className} />;
    case 'roofline_shape':
      return <RooflineShapeChart id={id} className={className} />;
    case 'wavelet_train':
      return <WaveletTrainChart id={id} className={className} />;
    case 'wddcp_infer':
      return <WddcpInferChart id={id} className={className} />;
    case 'official_ladder':
      return <OfficialLadderChart id={id} className={className} />;
    case 'ablation_capacity':
      return <AblationCapacityChart id={id} className={className} />;
    case 'mamba_topology':
      return <MambaTopologyChart id={id} className={className} />;
    case 'negative_ledger':
      return <NegativeLedgerChart id={id} className={className} />;
    case 'cross_scale':
      return <CrossScaleChart id={id} className={className} />;
  }
};
