import React from 'react';
import type { ChartId } from '../../data/slidesData';
import { DiagnosisChart } from './DiagnosisChart';
import { ArchitectureChart } from './ArchitectureChart';
import { RooflineChart } from './RooflineChart';
import { WaveletLoopChart } from './WaveletLoopChart';
import { LadderAblationChart } from './LadderAblationChart';
import { MambaAntChart } from './MambaAntChart';
import { CrossScaleChart } from './CrossScaleChart';

export const CHART_CATALOG: Array<{
  id: ChartId;
  code: string;
  slideCode: string;
  title: string;
  caption: string;
}> = [
  {
    id: 'diagnosis',
    code: 'Fig. 1',
    slideCode: '02',
    title: '径向频谱缺口 × 亚像素错位敏感度双联诊断',
    caption: '最高倍频程功率比骤降至 0.436（a*=0.86）；8×8 网格 0.476 px 斑块错位将 ×2 参考带压至 34.4–35.7 dB。',
  },
  {
    id: 'architecture',
    code: 'Fig. 2',
    slideCode: '03',
    title: 'WaveSR Stride-1 空间尺度分工 × 1:2:4:4 解析配比',
    caption: '浅层 128²/64² 规则卷积保相位（+0.55 dB），深层 32²/16² 开自注意力；c_l·s_l=8192 消除 L4 91.4% 参数冗余。',
  },
  {
    id: 'roofline',
    code: 'Fig. 3',
    slideCode: '04',
    title: 'RTX 4090 Roofline 算效剖析 × 1.28M 预算工时对比',
    caption: '全员计算受限；通道对齐 U-Net 宽128 MFU 34.7% > DiT-S 30.8%，交付宽64吞吐快 7.4×，同预算快约 25×。',
  },
  {
    id: 'wavelet_loop',
    code: 'Fig. 4',
    slideCode: '05',
    title: 'Haar 正交棱镜双向闭环 × 损失解耦与 WD-DCP 步长扫描',
    caption: '训练端 2 级 Haar 高频 + 4 向平移 + Muon（胜拆网 +0.46 dB）；推理端 WD-DCP 高频增量严格 0.000000 仅纠低频。',
  },
  {
    id: 'ladder_ablation',
    code: 'Fig. 5',
    slideCode: '06',
    title: 'A-strict 12 组阶梯榜 × 单因子消融与容量饱和双轴',
    caption: '纯 U-Net 34.17 dB 已超 7 外部基线；WaveSR 34.46 dB（无投影 87/100 胜 SwinIR）；扩容 4× 仅 +0.05 dB。',
  },
  {
    id: 'mamba_ant',
    code: 'Fig. 6',
    slideCode: '07',
    title: 'Mamba Out! 《三体Ⅱ》蚂蚁爬墓碑拓扑 × 负面路线定量落差',
    caption: '1D 光栅将垂直近邻拉隔一整行 W；等 328k 落后 −2.28 dB，4.7× 样本仍不敌 0.59M VDSR，官核 MFU ≥3.6%。',
  },
  {
    id: 'cross_scale',
    code: 'Fig. 7',
    slideCode: '08',
    title: '跨尺度（×2 / ×3 / ×4）参考带对照 × 四条审慎证据边界',
    caption: '×2 落带、×4 贴边、×3 留 0.87 dB 优化余量且最优 λ 呈 8→2→5 漂移；明确不越界外推的四条证据边界。',
  },
];

export const ChartRenderer: React.FC<{ chartId: ChartId; id?: string; className?: string }> = ({
  chartId,
  id,
  className,
}) => {
  switch (chartId) {
    case 'diagnosis':
      return <DiagnosisChart id={id} className={className} />;
    case 'architecture':
      return <ArchitectureChart id={id} className={className} />;
    case 'roofline':
      return <RooflineChart id={id} className={className} />;
    case 'wavelet_loop':
      return <WaveletLoopChart id={id} className={className} />;
    case 'ladder_ablation':
      return <LadderAblationChart id={id} className={className} />;
    case 'mamba_ant':
      return <MambaAntChart id={id} className={className} />;
    case 'cross_scale':
      return <CrossScaleChart id={id} className={className} />;
  }
};
