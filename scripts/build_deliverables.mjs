import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import PptxGenJS from 'pptxgenjs';
import {
  AlignmentType,
  BorderStyle,
  Document,
  HeadingLevel,
  ImageRun,
  Packer,
  Paragraph,
  ShadingType,
  Table,
  TableCell,
  TableRow,
  TextRun,
  WidthType,
} from 'docx';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const FIGS = path.join(ROOT, 'docs', 'figs');
const PUB_FIGS = path.join(ROOT, 'public', 'figs');
const PUB_DL = path.join(ROOT, 'public', 'downloads');

fs.mkdirSync(PUB_FIGS, { recursive: true });
fs.mkdirSync(PUB_DL, { recursive: true });

// Read PNG natural dimensions directly from IHDR chunk
function pngSize(filePath) {
  const buf = fs.readFileSync(filePath);
  const w = buf.readUInt32BE(16);
  const h = buf.readUInt32BE(20);
  return { w, h, ratio: w / h };
}

// Compute aspect-preserving bounding box (centered inside target rect)
function fitBox(imgPath, x, y, maxW, maxH) {
  const { ratio } = pngSize(imgPath);
  let w = maxW;
  let h = w / ratio;
  if (h > maxH) {
    h = maxH;
    w = h * ratio;
  }
  return {
    x: x + (maxW - w) / 2,
    y: y + (maxH - h) / 2,
    w,
    h,
  };
}

// Palette (Museum Editorial Academic)
const C = {
  bg: 'FAFAF8',
  white: 'FFFFFF',
  surface: 'F3F5F8',
  navy: '0F2D5C',
  navyDark: '0A1E3F',
  blue: '1E4FA8',
  teal: '0F766E',
  tealBg: 'EDF7F6',
  amber: 'B45309',
  amberBg: 'FEF7EC',
  red: 'B91C1C',
  redBg: 'FDF2F2',
  ink: '1A1D23',
  body: '334155',
  muted: '64748B',
  line: 'D8DEE6',
  gold: 'F5C451',
};

const FONT = 'Microsoft YaHei';
const MONO = 'Consolas';

// ============================================================================
// PART 1: BUILD REFINED 14-SLIDE CV COURSE PPTX (11 MAIN + 3 Q&A APPENDIX)
// ============================================================================
async function buildPptx() {
  const pptx = new PptxGenJS();
  pptx.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in
  pptx.author = '肖阳、谢志得、曲泽阳、房天乐';
  pptx.title = '面向二维物理逆问题的真实图像超分辨率重建：WaveSR 架构设计与单卡工程实践';
  pptx.subject = 'Computer Vision 课程项目汇报 · RealSR V3 ×2';

  const TOTAL = 16;

  function addHeader(slide, section, title, subtitle, pageNum, isAppendix = false) {
    slide.background = { color: C.bg };
    // Subtle top rule
    slide.addShape(pptx.ShapeType.rect, {
      x: 0,
      y: 0,
      w: 13.333,
      h: 0.06,
      fill: { color: isAppendix ? C.muted : C.navy },
      line: { type: 'none' },
    });
    // Section kicker
    slide.addText(section, {
      x: 0.6,
      y: 0.22,
      w: 9.5,
      h: 0.26,
      fontFace: FONT,
      fontSize: 9.5,
      bold: true,
      color: isAppendix ? C.muted : C.teal,
      margin: 0,
    });
    // Main takeaway headline
    slide.addText(title, {
      x: 0.6,
      y: 0.48,
      w: 12.1,
      h: 0.48,
      fontFace: FONT,
      fontSize: 21,
      bold: true,
      color: C.navy,
      margin: 0,
    });
    // Concise deck / subtitle
    if (subtitle) {
      slide.addText(subtitle, {
        x: 0.6,
        y: 0.98,
        w: 12.1,
        h: 0.28,
        fontFace: FONT,
        fontSize: 10.5,
        color: C.muted,
        margin: 0,
      });
    }
    // Hairline rule under header
    slide.addShape(pptx.ShapeType.line, {
      x: 0.6,
      y: 1.32,
      w: 12.133,
      h: 0,
      line: { color: C.line, width: 0.75 },
    });
    // Clean footer
    slide.addText('RealSR V3 ×2 · Computer Vision 课程项目汇报', {
      x: 0.6,
      y: 7.12,
      w: 8.0,
      h: 0.24,
      fontFace: FONT,
      fontSize: 8.5,
      color: C.muted,
      margin: 0,
    });
    slide.addText(`${String(pageNum).padStart(2, '0')} / ${TOTAL}`, {
      x: 11.4,
      y: 7.12,
      w: 1.33,
      h: 0.24,
      fontFace: MONO,
      fontSize: 8.5,
      color: C.muted,
      align: 'right',
      margin: 0,
    });
  }

  function addCard(slide, x, y, w, h, { title, body, accent = C.navy, fill = C.white, titleSize = 11.5, bodySize = 9.5 } = {}) {
    slide.addShape(pptx.ShapeType.rect, {
      x,
      y,
      w,
      h,
      fill: { color: fill },
      line: { color: C.line, width: 0.75 },
    });
    // Subtle top accent hairline (1.5pt, clean editorial)
    slide.addShape(pptx.ShapeType.rect, {
      x,
      y,
      w,
      h: 0.04,
      fill: { color: accent },
      line: { type: 'none' },
    });
    if (title) {
      slide.addText(title, {
        x: x + 0.16,
        y: y + 0.12,
        w: w - 0.32,
        h: 0.32,
        fontFace: FONT,
        fontSize: titleSize,
        bold: true,
        color: accent,
        margin: 0,
        valign: 'top',
      });
    }
    if (body) {
      slide.addText(body, {
        x: x + 0.16,
        y: y + (title ? 0.44 : 0.14),
        w: w - 0.32,
        h: h - (title ? 0.54 : 0.26),
        fontFace: FONT,
        fontSize: bodySize,
        color: C.body,
        lineSpacingMultiple: 1.28,
        margin: 0,
        valign: 'top',
      });
    }
  }

  function addFittedImage(slide, filename, x, y, maxW, maxH, framed = true) {
    const imgPath = path.join(FIGS, filename);
    if (framed) {
      slide.addShape(pptx.ShapeType.rect, {
        x,
        y,
        w: maxW,
        h: maxH,
        fill: { color: C.white },
        line: { color: C.line, width: 0.75 },
      });
    }
    const pad = framed ? 0.08 : 0;
    const box = fitBox(imgPath, x + pad, y + pad, maxW - pad * 2, maxH - pad * 2);
    slide.addImage({ path: imgPath, x: box.x, y: box.y, w: box.w, h: box.h });
  }

  // ------------------------------------------------------------------
  // SLIDE 01: COVER (Dark Editorial Lapis)
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    s.background = { color: C.navyDark };
    // Subtle geometric accent panel on right
    s.addShape(pptx.ShapeType.rect, {
      x: 8.65,
      y: 0,
      w: 4.683,
      h: 7.5,
      fill: { color: C.navy },
      line: { type: 'none' },
    });
    s.addShape(pptx.ShapeType.line, {
      x: 8.65,
      y: 0.6,
      w: 0,
      h: 6.3,
      line: { color: '274C82', width: 1 },
    });

    s.addText('COMPUTER VISION 课程项目汇报 · REALSR V3 ×2', {
      x: 0.75,
      y: 0.85,
      w: 7.4,
      h: 0.3,
      fontFace: MONO,
      fontSize: 10,
      color: '93B4E0',
      bold: true,
      margin: 0,
    });
    s.addText('面向二维物理逆问题的\n真实图像超分辨率重建', {
      x: 0.75,
      y: 1.45,
      w: 7.5,
      h: 1.55,
      fontFace: FONT,
      fontSize: 34,
      bold: true,
      color: C.white,
      lineSpacingMultiple: 1.18,
      margin: 0,
    });
    s.addText('WaveSR 空间—频域架构设计与单卡 RTX 4090 工程实践', {
      x: 0.75,
      y: 3.15,
      w: 7.4,
      h: 0.45,
      fontFace: FONT,
      fontSize: 15,
      color: C.gold,
      bold: true,
      margin: 0,
    });
    s.addShape(pptx.ShapeType.line, {
      x: 0.75,
      y: 3.85,
      w: 6.8,
      h: 0,
      line: { color: '2C528A', width: 1 },
    });
    s.addText(
      '先诊断双焦实拍的物理误差边界，再让网络二维几何先验、正交频域目标与 GPU 硬件计算形态协同对齐。',
      {
        x: 0.75,
        y: 4.1,
        w: 7.2,
        h: 0.9,
        fontFace: FONT,
        fontSize: 12.5,
        color: 'CBD5E1',
        lineSpacingMultiple: 1.4,
        margin: 0,
      }
    );

    s.addText('团队成员：肖阳 · 谢志得 · 曲泽阳 · 房天乐', {
      x: 0.75,
      y: 6.15,
      w: 7.4,
      h: 0.3,
      fontFace: FONT,
      fontSize: 11,
      color: C.white,
      margin: 0,
    });
    s.addText('2026 年 11 月 · 统一 A-strict 官方全图评测（100 对测试集 · 156 份实验归档）', {
      x: 0.75,
      y: 6.48,
      w: 7.4,
      h: 0.28,
      fontFace: FONT,
      fontSize: 9.5,
      color: '94A3B8',
      margin: 0,
    });

    // Right KPI column (clean unboxed metrics with hairline dividers)
    const kpis = [
      { val: '34.46 dB', label: 'PSNR-Y · SSIM-Y 0.9284', sub: '18.67M WaveSR · 超 7 大重训基线 (+0.44 dB vs SwinIR)' },
      { val: '87 / 100', label: '逐图统计显著占优', sub: '无投影版 vs SwinIR-classical (p = 1.31×10⁻¹⁴)' },
      { val: '7.4× 吞吐', label: '233 vs 31.7 img/s', sub: 'U-Net 宽128 MFU 34.7% > DiT 30.8% · 同预算快 SRFormer 25×' },
      { val: '3.1× 加载', label: '零拷贝 memmap + 门禁', sub: '31.2 GB 共享缓存 · 8/8 官方基线 2.5 天零报错复现' },
    ];
    kpis.forEach((k, idx) => {
      const y = 1.15 + idx * 1.42;
      if (idx > 0) {
        s.addShape(pptx.ShapeType.line, {
          x: 9.15,
          y: y - 0.16,
          w: 3.6,
          h: 0,
          line: { color: '274C82', width: 0.75 },
        });
      }
      s.addText(k.val, {
        x: 9.15,
        y,
        w: 3.6,
        h: 0.42,
        fontFace: MONO,
        fontSize: 22,
        bold: true,
        color: idx === 0 ? C.gold : C.white,
        margin: 0,
      });
      s.addText(k.label, {
        x: 9.15,
        y: y + 0.44,
        w: 3.6,
        h: 0.26,
        fontFace: FONT,
        fontSize: 10.5,
        bold: true,
        color: 'BFDBFE',
        margin: 0,
      });
      s.addText(k.sub, {
        x: 9.15,
        y: y + 0.7,
        w: 3.6,
        h: 0.42,
        fontFace: FONT,
        fontSize: 8.8,
        color: '94A3B8',
        margin: 0,
      });
    });

    s.addNotes(
      '各位老师、同学大家好。我们小组的课程项目聚焦真实世界单幅图像超分辨率，实验基准为 RealSR V3 ×2。相比固定双三次核的合成超分，真实单反变焦实拍同时叠加了非平稳光学模糊、传感器噪声和亚像素配准残差。我们先拆清误差来源，再让网络几何先验、频域目标和 RTX 4090 硬件形态共同对齐二维物理问题。最终 18.67M WaveSR 取得 34.46 dB PSNR-Y，领先同协议重训的全部 7 个经典基线，训练吞吐比 DiT 快 7.4 倍。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 02: RESEARCH SPINE & CORE ARCHITECTURE
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '01 · 研究主线',
      '以物理诊断驱动模型设计，以硬件实测反哺单卡工程',
      '面对 390 对真实配对与单卡 RTX 4090 约束，四步因果递进替代盲目堆参',
      2
    );

    const steps = [
      {
        num: '01',
        title: '退化误差溯源',
        accent: C.navy,
        metric: '参考带 34.4–35.7 dB',
        points: '• 传感器噪底 49.05 dB 非瓶颈\n• 0.3–0.4 px 斑块错位定参考带\n• 缺失锁死 1/4–1/2 最高倍频程\n  (功率比 0.436, a* = 0.86)',
      },
      {
        num: '02',
        title: '空间—频域建模',
        accent: C.teal,
        metric: 'WaveSR 34.46 dB',
        points: '• Stride-1 保相位 (+0.55 dB)\n• c_l·s_l=8192 → 1:2:4:4 均衡配比\n• 训练 Haar 高频 + 4 向平移 + Muon\n• 推理 WD-DCP 冻结高频只纠低频',
      },
      {
        num: '03',
        title: 'RTX 4090 Infra 工程',
        accent: C.blue,
        metric: '吞吐 7.4× · 加载 3.1×',
        points: '• 统一 fwd+bwd 口径 MFU 剖析\n• U-Net 宽128 34.7% > DiT 30.8%\n• 31.2 GB 零拷贝 memmap + 线程锁\n• tiling_gate 门禁 + 幂等串行调度',
      },
      {
        num: '04',
        title: '同协议验证与止损',
        accent: C.amber,
        metric: '87/100 胜 · Mamba 关线',
        points: '• 7 大外部基线官方原码同协议重训\n• 零预训练 U-Net 已超全部 7 基线\n• 8 臂 Mamba 矩阵证伪 (-2.28 dB)\n• 像素/潜空间流匹配与拆网止损',
      },
    ];

    steps.forEach((st, i) => {
      const x = 0.6 + i * 3.1;
      const w = 2.86;
      s.addShape(pptx.ShapeType.rect, {
        x,
        y: 1.65,
        w,
        h: 4.15,
        fill: { color: C.white },
        line: { color: C.line, width: 0.75 },
      });
      s.addShape(pptx.ShapeType.rect, {
        x,
        y: 1.65,
        w,
        h: 0.05,
        fill: { color: st.accent },
        line: { type: 'none' },
      });
      s.addText(st.num, {
        x: x + 0.18,
        y: 1.82,
        w: 0.7,
        h: 0.35,
        fontFace: MONO,
        fontSize: 18,
        bold: true,
        color: st.accent,
        margin: 0,
      });
      s.addText(st.title, {
        x: x + 0.18,
        y: 2.22,
        w: w - 0.36,
        h: 0.34,
        fontFace: FONT,
        fontSize: 14,
        bold: true,
        color: C.ink,
        margin: 0,
      });
      s.addText(st.metric, {
        x: x + 0.18,
        y: 2.6,
        w: w - 0.36,
        h: 0.28,
        fontFace: MONO,
        fontSize: 10.5,
        bold: true,
        color: st.accent,
        margin: 0,
      });
      s.addShape(pptx.ShapeType.line, {
        x: x + 0.18,
        y: 2.96,
        w: w - 0.36,
        h: 0,
        line: { color: C.line, width: 0.5 },
      });
      s.addText(st.points, {
        x: x + 0.18,
        y: 3.12,
        w: w - 0.36,
        h: 2.5,
        fontFace: FONT,
        fontSize: 10,
        color: C.body,
        lineSpacingMultiple: 1.45,
        margin: 0,
      });
    });

    // Bottom protocol strip
    s.addShape(pptx.ShapeType.rect, {
      x: 0.6,
      y: 6.08,
      w: 12.133,
      h: 0.8,
      fill: { color: C.surface },
      line: { color: C.line, width: 0.75 },
    });
    s.addText(
      '统一实验契约（A-strict）  |  390 训练 / 16 验证 / 100 官方测试（Canon 50 + Nikon 50）物理隔离  ·  BT.601 limited-range Y（uint8, shave=0） ·  SSIM-Y（crop=5） ·  统一滑窗 tile=64 / pad=16。\n研究边界：所有架构与效率结论限定于 RealSR V3 小样本实拍与单卡 RTX 4090 预算；经验参考带非数学硬上界。',
      {
        x: 0.8,
        y: 6.18,
        w: 11.73,
        h: 0.6,
        fontFace: FONT,
        fontSize: 9.2,
        color: C.body,
        lineSpacingMultiple: 1.35,
        margin: 0,
      }
    );

    s.addNotes(
      '一页交代整套工作的因果脉络。RealSR ×2 只有 390 对真实训练样本且存在非平滑局部错位。我们按四步推进：第一步先诊断再建模；第二步空间与频域协同建模；第三步把单卡 RTX 4090 的算效与基建做到位；第四步正面验证并给负面路线提供退场依据。底部明确了全篇统一的 A-strict 全图评测契约和结论边界。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 03: DEGRADATION DIAGNOSIS
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '02 · 退化误差诊断',
      '瓶颈在最高倍频程（0.436）与非平滑斑块错位，而非相机噪底',
      '在训练模型前以确定性免训练探针（diffusion/oracle.py + 频谱/网格诊断）定位误差来源',
      3
    );

    addFittedImage(s, 'fig_diag_p03.png', 0.6, 1.48, 12.133, 3.85, true);

    addCard(s, 0.6, 5.48, 3.88, 1.46, {
      title: '1. 高频缺口锁死最高倍频程',
      body: '1/64–1/8 功率比均 ≥1.007，缺口集中在 1/4–1/2（0.436）。纹理区最优增益 a* = 0.86 < 1，说明是细节缺失而非欠锐化。',
      accent: C.red,
    });
    addCard(s, 4.72, 5.48, 3.88, 1.46, {
      title: '2. 错位而非噪声决定参考带',
      body: 'Donoho MAD 噪底高达 49.05 dB，理想带宽+噪声为 40.1 dB；0.3–0.4 px 亚像素错位将 ×2 参考带压至 34.4–35.7 dB。',
      accent: C.navy,
    });
    addCard(s, 8.85, 5.48, 3.88, 1.46, {
      title: '3. 8×8 网格证伪平滑径向畸变',
      body: '估计器精度 0.018 px；4×4 残差 0.23–0.28 px，加密至 8×8 反升至 0.476 px（27.3×）且径向斜率反号（t = -0.56），呈景深斑块分布。',
      accent: C.teal,
    });

    s.addNotes(
      '动网络前，我们先对数据做了免训练误差分解。右图表明相机噪底高达 49.05 dB，远非障碍；真正把 ×2 保真参考带压低到 34.4–35.7 dB 的是 0.3–0.4 px 级亚像素配准残差，8×8 加密网格残差升至 0.476 px 且径向斜率反号，证明是景深导致的非平滑斑块错位。左图显示中低频功率比都在 1.0 以上，真正缺口集中在 1/4–1/2 最高倍频程（0.436），a*=0.86 说明是真实细节缺失，简单锐化反降纹理相关性。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 04: MODEL CAPABILITY (1) — SPATIAL SCALE DIVISION
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '03 · 模型能力（一）：空间尺度分工',
      '全分辨率 Stride-1 保相位（+0.55 dB），标度律解析导出 1:2:4:4',
      'WaveSR 主干（18.67M）：浅层 128²/64² 卷积守亚像素相位，深层 32²/16² 注意力聚全局',
      4
    );

    addFittedImage(s, 'fig1_arch_backbone.png', 0.6, 1.48, 7.25, 3.92, true);
    addFittedImage(s, 'fig_unet_shape.png', 8.05, 1.48, 4.68, 3.92, true);

    addCard(s, 0.6, 5.54, 3.88, 1.4, {
      title: 'Stride-1 入口 + 零初始化头',
      body: '先双三次对齐高分网格再提特征，避免浅层降采样损相位。同 64 通道 Stride-2→Stride-1 单项 +0.55 dB；第 0 步严守 31.73 dB 地板。',
      accent: C.navy,
    });
    addCard(s, 4.72, 5.54, 3.88, 1.4, {
      title: '浅层卷积 · 深层注意力分工',
      body: '128²/64² 用规则 3×3 卷积保留边缘局部性；待 32²/16² 空间位置数缩减 16–64× 后再启用自注意力，兼顾精度与效率。',
      accent: C.teal,
    });
    addCard(s, 8.85, 5.54, 3.88, 1.4, {
      title: '解析配比 c_l · s_l = 8192',
      body: '由 P∝Σc²、F∝Σc²s²、M∝Σcs² 导出 64/128/256/256：前三层算力均稳 30.8%，消除 1:1:2:8 将 91.4% 参数挤在 L4 的冗余。',
      accent: C.blue,
    });

    s.addNotes(
      '带着诊断看骨干设计。真实超分需要在目标分辨率守住亚像素相位，因此先双三次对齐到高分网格再走 Stride-1 入口，配合零初始化残差头稳站 31.73 dB 地板。浅层 128²/64² 用规则 3×3 卷积保局部相位，深层 32²/16² 缩减空间点数后再开注意力。仅 Stride-2 改 Stride-1 单项 +0.55 dB，远超 4 倍扩参的 +0.05 dB。右图展示由 c_l·s_l=8192 解析导出的 1:2:4:4 通道配比，消除旧 1:1:2:8 将 91.4% 参数堆积在最小层的冗余。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 05: MODEL CAPABILITY (2) — TRAINING WAVELET + MUON
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '04 · 模型能力（二）：训练端频域解耦与正交优化',
      '损失端正交 Haar 补高频（胜双路拆网 +0.46 dB）+ Muon 优化（+0.15 dB）',
      '保持单路骨干完整跨尺度交互，将频域解耦放在目标函数与二维权重几何更新',
      5
    );

    addFittedImage(s, 'fig_wavelet_loss_arch.png', 0.6, 1.48, 12.133, 2.68, true);

    // Formula bar
    s.addShape(pptx.ShapeType.rect, {
      x: 0.6,
      y: 4.3,
      w: 12.133,
      h: 0.58,
      fill: { color: C.surface },
      line: { color: C.line, width: 0.75 },
    });
    s.addText(
      '训练总目标：  L_total = ‖ŷ − y‖₁  +  (λ/4) · Σ_{δ∈S₄} Σ_{j=1..2} Σ_{b∈{LH,HL,HH}} ‖ W_{j,b}(T_δ ŷ) − W_{j,b}(T_δ y) ‖₁      (λ = 8,  S₄ = {(0,0),(1,0),(0,1),(1,1)})',
      {
        x: 0.78,
        y: 4.4,
        w: 11.78,
        h: 0.38,
        fontFace: MONO,
        fontSize: 9.8,
        bold: true,
        color: C.navy,
        margin: 0,
        valign: 'middle',
      }
    );

    addCard(s, 0.6, 5.04, 3.88, 1.88, {
      title: '剔除 LL + 4 向二进平移',
      body: '正交分解显式剔除 LL 低频，避免重复惩罚实拍测光漂移，梯度聚焦 1/4–1/2 高频缺口；4 向循环平移推理零开销消除 1 px 移位跳变（单前向 MUSIQ 56.02）。',
      accent: C.teal,
    });
    addCard(s, 4.72, 5.04, 3.88, 1.88, {
      title: '损失解耦胜拆网 · Haar 已饱和',
      body: '单路骨干+损失解耦达 34.31 dB，双路拆频网络切断跨尺度交互跌至 33.85 dB（-0.46 dB）；更复杂的 db2/db4/DTCWT 均未超过紧支撑 Haar。',
      accent: C.navy,
    });
    addCard(s, 8.85, 5.04, 3.88, 1.88, {
      title: 'Muon 二维权重正交更新',
      body: '≥2D 权重采用 5 步 Newton-Schulz 正交化（lr=5e-3, mom=0.95），1D 保留 AdamW + EMA 0.999。零预训练全学习率段胜 AdamW，独立提升 +0.15 dB。',
      accent: C.blue,
    });

    s.addNotes(
      '频域设计的核心是只在损失端解耦、不拆网络。相位不确定时纯像素 L1/L2 会平滑纹理，我们在像素 L1 外加 2 级正交 Haar 高频子带监督：第一剔除 LL 避免惩罚双焦测光漂移；第二做 4 向循环平移集成，推理零开销消除 1 px 位移敏感。对照表明单路损失解耦 34.31 dB 胜过双路拆网 33.85 dB，且 db2/db4/DTCWT 均未超过最简 Haar。配合 Muon 对二维以上权重做 5 步 Newton-Schulz 正交化，零预训练同配方稳赚 +0.15 dB。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 06: MODEL CAPABILITY (3) — INFERENCE WD-DCP & TRADEOFF
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '05 · 模型能力（三）：推理端低频一致性与感知权衡',
      '同一组正交基双向闭环：WD-DCP 冻结高频（增量 0.000000）仅纠低频',
      '免训练推理投影叠加 D4 八重自集成推至 34.46 dB / DISTS 0.1138（-2.1%），如实呈现感知—失真权衡',
      6
    );

    addFittedImage(s, 'fig_wddcp_infer.png', 0.6, 1.48, 5.75, 4.1, true);
    addFittedImage(s, 'fig_pd_zoom.png', 6.55, 1.48, 6.18, 4.1, true);

    // Compact comparison table on bottom left + insight card on bottom right
    const tblRows = [
      [
        { text: 'WaveSR (18.67M) 推理配置', options: { bold: true, color: C.white, fill: { color: C.navy } } },
        { text: 'PSNR-Y', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'DISTS ↓', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'NIQE ↓', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'MUSIQ ↑', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
      ],
      ['单次前向（无投影、无集成）', { text: '34.31', options: { align: 'right' } }, { text: '0.1162', options: { align: 'right' } }, { text: '6.7289', options: { align: 'right' } }, { text: '56.02', options: { align: 'right', bold: true } }],
      ['+ WD-DCP (η=0.12) 单前向', { text: '34.38', options: { align: 'right' } }, { text: '0.1135', options: { align: 'right', bold: true, color: C.teal } }, { text: '6.6309', options: { align: 'right', bold: true, color: C.teal } }, { text: '55.51', options: { align: 'right' } }],
      [
        { text: '+ WD-DCP + D4-TTA（交付）', options: { bold: true, color: C.navy, fill: { color: C.tealBg } } },
        { text: '34.46', options: { bold: true, color: C.navy, fill: { color: C.tealBg }, align: 'right' } },
        { text: '0.1138', options: { bold: true, color: C.teal, fill: { color: C.tealBg }, align: 'right' } },
        { text: '6.6719', options: { bold: true, color: C.navy, fill: { color: C.tealBg }, align: 'right' } },
        { text: '55.44', options: { color: C.body, fill: { color: C.tealBg }, align: 'right' } },
      ],
    ];
    s.addTable(tblRows, {
      x: 0.6,
      y: 5.72,
      w: 7.4,
      h: 1.24,
      fontFace: FONT,
      fontSize: 8.8,
      border: { pt: 0.5, color: C.line },
      valign: 'middle',
      colW: [3.2, 1.0, 1.05, 1.05, 1.1],
    });

    addCard(s, 8.2, 5.72, 4.53, 1.24, {
      title: '坦诚感知权衡与指标偏置',
      body: 'WD-DCP 改善 PSNR/DISTS/NIQE，同时令 MUSIQ 微降 0.58；真实高清 GT 的 MANIQA 仅 0.3273（低于多数重建图），故以保真与全参考 DISTS 为主判据。',
      accent: C.amber,
      titleSize: 10.5,
      bodySize: 8.8,
    });

    s.addNotes(
      '推理端反向使用同一组正交 Haar 基：把输出模拟退化后与实测低清图求残差，1 级 Haar 分解令高频回代系数严格置零，单测证实高频增量 0.000000，仅按步长 0.12 修正低频 LL。配合 D4 八重自集成推至 34.46 dB，全参考 DISTS 降 2.1% 到 0.1138。右图如实呈现感知—失真权衡，并指出 GT 自身 MANIQA 仅 0.3273 证明无参考指标对微锐化有偏置。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 07: INFRA ENGINEERING (1) — RTX 4090 ROOFLINE & MFU
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '06 · 系统与 Infra 工程（一）：算效与 Roofline 剖析',
      '全员计算受限：U-Net 通道对齐 MFU 34.7% > DiT 30.8%，吞吐快 7.4×',
      '统一 fwd+bwd+opt.step 与 FlopCounterMode 口径（RTX 4090 48 GB · BF16 峰值 165.2 TFLOPS / 1008 GB/s）',
      7
    );

    addFittedImage(s, 'fig_roofline.png', 0.6, 1.48, 6.2, 4.18, true);

    const mfuRows = [
      [
        { text: '模型配置 (batch)', options: { bold: true, color: C.white, fill: { color: C.navy } } },
        { text: 'GFLOP/图', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'TF', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'MFU', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: '吞吐 / 瓶颈机制', options: { bold: true, color: C.white, fill: { color: C.navy } } },
      ],
      ['U-Net 宽32 (bs64)', { text: '37.2', options: { align: 'right' } }, { text: '15.3', options: { align: 'right' } }, { text: '9.3%', options: { align: 'right' } }, '窄通道 K=32 降效 (-59%)'],
      [
        { text: 'WaveSR 宽64 (bs64)', options: { bold: true, color: C.navy, fill: { color: C.tealBg } } },
        { text: '141.6', options: { bold: true, color: C.navy, fill: { color: C.tealBg }, align: 'right' } },
        { text: '33.1', options: { bold: true, color: C.navy, fill: { color: C.tealBg }, align: 'right' } },
        { text: '20.0%', options: { bold: true, color: C.navy, fill: { color: C.tealBg }, align: 'right' } },
        { text: '233 图/秒 · 快 DiT 7.4×', options: { bold: true, color: C.teal, fill: { color: C.tealBg } } },
      ],
      [
        { text: 'U-Net 宽128 (bs32)', options: { bold: true, color: C.blue } },
        { text: '551.8', options: { align: 'right' } },
        { text: '57.4', options: { bold: true, align: 'right' } },
        { text: '34.7%', options: { bold: true, color: C.blue, align: 'right' } },
        '128 对齐消除核降级 (1.8×)',
      ],
      ['DiT-S 34M (bs16)', { text: '1604.6', options: { align: 'right' } }, { text: '50.8', options: { align: 'right' } }, { text: '30.8%', options: { align: 'right' } }, '31.7 图/秒 (64% 耗在 n²)'],
      ['Mamba 官核 (bs16)', { text: '190.0', options: { align: 'right' } }, { text: '≥5.9', options: { align: 'right' } }, { text: '≥3.6%', options: { color: C.red, bold: true, align: 'right' } }, '下界 · 扫描状态访存受限'],
    ];
    s.addTable(mfuRows, {
      x: 7.0,
      y: 1.48,
      w: 5.73,
      h: 2.38,
      fontFace: FONT,
      fontSize: 8.6,
      border: { pt: 0.5, color: C.line },
      valign: 'middle',
      colW: [1.65, 0.8, 0.58, 0.68, 2.02],
    });

    addCard(s, 7.0, 4.02, 5.73, 1.64, {
      title: '两项系统规律（纠正早期 3× 口径误判）',
      body: '1. 瓶颈在 GEMM 宽度而非显存带宽：WaveSR (12,422) 与 DiT-S (1,962) 均远高于拐点 164；宽 32 反慢 2.6×，宽 128 对齐 MFU 反超 DiT-S。\n2. 利用率 ≠ 任务效率：DiT-S 将 64% 算力耗于全分辨率 4096-token 注意力；交付宽 64 单图仅 141.6 GFLOP，训练快 7.4×。',
      accent: C.navy,
      titleSize: 10.8,
      bodySize: 9.0,
    });

    // Bottom wall-clock bar
    s.addShape(pptx.ShapeType.rect, {
      x: 0.6,
      y: 5.84,
      w: 12.133,
      h: 1.06,
      fill: { color: C.surface },
      line: { color: C.line, width: 0.75 },
    });
    s.addText('同 1.28M 样本预算实测训练工时对比（单卡 RTX 4090）', {
      x: 0.82,
      y: 5.95,
      w: 11.7,
      h: 0.26,
      fontFace: FONT,
      fontSize: 10,
      bold: true,
      color: C.navy,
      margin: 0,
    });
    s.addText(
      'U-Net 基线（224 img/s） 1.6 h    ·    SwinIR-classical（bs8） 6.3 h    ·    SRFormer（win24, 576 tok/窗） 28.2 h    ·    HAT-L（bs4, 满额预估） 39.9 h   →   同预算快约 25×',
      {
        x: 0.82,
        y: 6.28,
        w: 11.7,
        h: 0.45,
        fontFace: MONO,
        fontSize: 9.8,
        bold: true,
        color: C.teal,
        margin: 0,
      }
    );

    s.addNotes(
      '架构好不好还要上真机拉 Roofline。我们统一到完整训练步 fwd+bwd+opt.step 和 FlopCounterMode 口径，纠正了早期混用 forward-only 造成的 3 倍偏差。左图显示全员都在计算受限区，显存带宽不是瓶颈，真正卡住卷积利用率的是通道维 GEMM 宽度：宽 32 反慢 2.6 倍，宽 128 对齐后 MFU 34.7% 反超 DiT-S 的 30.8%。同时 DiT-S 把 64% 算力花在 4096-token 二次注意力上，交付宽 64 吞吐 233 对 31.7 图每秒快 7.4 倍，同 1.28M 预算较 SRFormer/HAT-L 快约 25 倍。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 08: INFRA ENGINEERING (2) — 4 REUSABLE INFRA SYSTEMS
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '07 · 系统与 Infra 工程（二）：单卡全栈训练与评测基建',
      '四项可复用工程底座：数据加载提速 3.1×，8/8 基线 2.5 天零报错',
      '从 156 份实验评测的真实排障记录中沉淀为自动化、可审计的单卡工作流',
      8
    );

    const pillars = [
      {
        tag: '01 · 零拷贝数据管线',
        kpi: '84 → 258 samples/s (3.1×)',
        accent: C.teal,
        cause: '瓶颈定位：大 PNG 解码 10.95 ms/项；12 worker × 24 OMP = 288 线程抢占 24 核，小卷积退化 ~14×。',
        fix: '工程落地：21 秒构建 31.23 GB / 4,562 张 memmap 共享缓存；worker_init_fn 锁定 torch.set_num_threads(1)；启动日志强检命中率，杜绝静默回退。',
      },
      {
        tag: '02 · 显存拐点自动选批',
        kpi: '≤ 40 GB 吞吐最优 · 锁 1.28M 样本',
        accent: C.navy,
        cause: '反直觉实测：该 4090 超 ~40 GB 后超线性降速（bs 390→768 显存 19.1→37.0 GB，吞吐 1083→1067 反降）。',
        fix: '工程落地：排程前运行 probe_batches.sh 取 ≤40 GB 最高吞吐 batch；跨架构严格锁定 batch×steps = 1.28M；计算受限正式臂禁用 grad-ckpt。',
      },
      {
        tag: '03 · 烧卡前正确性门禁',
        kpi: 'tiling_gate 45–59 dB · 拦截 2 真 Bug',
        accent: C.blue,
        cause: '隐蔽风险：边缘分块尺寸不对齐与硬编码残差极易产生静默掉点或中途崩溃。',
        fix: '工程落地：开训前强检整图 vs 拼图（≥30 dB），当场拦下 HAT win=16 边缘 72 崩溃与累加器遮蔽 Bug；解除三处 -9 dB 硬编码残差；model_factory strict=True。',
      },
      {
        tag: '04 · 幂等串行调度与总账',
        kpi: '8/8 基线 2.5 天零故障 · 156 份入账',
        accent: C.amber,
        cause: '单卡现实：单臂占满显存，手动接续与跨目录读数极易失真或配置漂移。',
        fix: '工程落地：tmux + nohup setsid + wait_gpu(<2000 MiB) + eval.json 幂等 SKIP；全量回审 args.json 堵住默认 --batch 8 坑；单一真相源 RESULT_LEDGER & INFRA。',
      },
    ];

    pillars.forEach((p, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const x = 0.6 + col * 6.2;
      const y = 1.54 + row * 2.74;
      const w = 5.93;
      const h = 2.52;

      s.addShape(pptx.ShapeType.rect, {
        x,
        y,
        w,
        h,
        fill: { color: C.white },
        line: { color: C.line, width: 0.75 },
      });
      s.addShape(pptx.ShapeType.rect, {
        x,
        y,
        w,
        h: 0.05,
        fill: { color: p.accent },
        line: { type: 'none' },
      });
      s.addText(p.tag, {
        x: x + 0.2,
        y: y + 0.16,
        w: 2.7,
        h: 0.3,
        fontFace: FONT,
        fontSize: 12,
        bold: true,
        color: p.accent,
        margin: 0,
      });
      s.addText(p.kpi, {
        x: x + 2.85,
        y: y + 0.17,
        w: 2.88,
        h: 0.28,
        fontFace: MONO,
        fontSize: 9.5,
        bold: true,
        color: C.ink,
        align: 'right',
        margin: 0,
      });
      s.addShape(pptx.ShapeType.line, {
        x: x + 0.2,
        y: y + 0.54,
        w: w - 0.4,
        h: 0,
        line: { color: C.line, width: 0.5 },
      });
      s.addText(p.cause, {
        x: x + 0.2,
        y: y + 0.66,
        w: w - 0.4,
        h: 0.72,
        fontFace: FONT,
        fontSize: 9.5,
        color: C.muted,
        lineSpacingMultiple: 1.32,
        margin: 0,
      });
      s.addText(p.fix, {
        x: x + 0.2,
        y: y + 1.44,
        w: w - 0.4,
        h: 0.96,
        fontFace: FONT,
        fontSize: 9.6,
        color: C.ink,
        lineSpacingMultiple: 1.34,
        margin: 0,
      });
    });

    s.addNotes(
      '单卡跑完 156 份可复现实验背后有四项实打实的工程基建：一是 31.23 GB 零拷贝 memmap 缓存加单进程单线程，消除 PNG 解码和 288 个 OMP 线程抢占 24 核，加载提速 3.1 倍到 258 samples/s；二是按 40 GB 显存吞吐拐点自动选批并锁死 1.28M 样本预算；三是烧卡前过 tiling_gate 门禁，当场抓出 HAT 边缘窗 72 崩溃和累加器变量遮蔽两个真 Bug，并修掉三处 -9 dB 硬编码残差；四是 wait_gpu 与 eval.json 幂等串行调度，8 个官方基线 2.5 天零报错跑完。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 09: MAIN RESULTS & TRACEABLE ABLATION
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '08 · 核心实验结果与可溯源消融',
      '全面领先 7 大重训基线（+0.44 dB / 87 胜 13 负）；保相位胜过四倍扩参',
      '左：官方原码同协议重训阶梯（明确标注早停与预训练分层）  ·  右：单一控制组消融与容量饱和曲线',
      9
    );

    addFittedImage(s, 'fig3_official_ladder.png', 0.6, 1.48, 6.22, 3.92, true);
    addFittedImage(s, 'fig4_ablation_mfu.png', 7.0, 1.48, 5.73, 3.92, true);

    addCard(s, 0.6, 5.54, 3.88, 1.4, {
      title: '骨干与完整配方双领先',
      body: '纯 AdamW+L1 的 U-Net 基线（34.17 dB, 1.6 h）已超全部 7 外部基线；WaveSR 达 34.46 dB（+0.44 vs SwinIR），无投影版逐图 87/100 胜（p=1.31×10⁻¹⁴）。',
      accent: C.navy,
      bodySize: 8.9,
    });
    addCard(s, 4.72, 5.54, 3.88, 1.4, {
      title: '单因子贡献清晰可溯源',
      body: 'Stride-1 (+0.55) > Muon (+0.15) > Haar (+0.13) > TTA (+0.10) > 预训练 (+0.09) > WD-DCP (+0.07) > 4 向平移 (+0.02)；严格单一对照不跨基线硬加。',
      accent: C.teal,
      bodySize: 8.9,
    });
    addCard(s, 8.85, 5.54, 3.88, 1.4, {
      title: '小样本下重型模型收益倒挂',
      body: '40.7M HAT-L 早停仅 33.59 dB；宽 64→128 参数翻 4 倍仅 +0.05 dB（尽管 MFU 升至 34.7%）；跨预算 WaveSR-L (41.2M) 仅再增 +0.08 dB。',
      accent: C.amber,
      bodySize: 8.9,
    });

    s.addNotes(
      '所有对比均使用官方原码在同一 A-strict 协议重训。左图阶梯显示，剥离所有外挂的纯 U-Net 基线 34.17 dB（1.6 h）就超过了全部 7 个经典基线；完整 WaveSR 达 34.46 dB，领先 SwinIR +0.44 dB，无投影版 100 对逐图 87 胜 13 负，p=1.31×10⁻¹⁴。右图单因子消融中 Stride-1 保相位 +0.55 dB 遥遥领先，而 18.7M 扩到 72.5M 翻四倍参数仅增 +0.05 dB。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 10: NEGATIVE ROUTES & MAMBA OUT
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '09 · 负面路线实证检验与适用边界',
      '8 组受控矩阵证伪小样本 Mamba（-2.28 dB / MFU ≥3.6%），同步关停生成式分支',
      '以 0.59M VDSR 作为小参数锚点回应容量质疑，用质量与算效双证据给出止损边界',
      10
    );

    addFittedImage(s, 'fig_negative_bars.png', 0.6, 1.48, 5.95, 4.18, true);

    const mbRows = [
      [
        { text: '受控模型（同协议）', options: { bold: true, color: C.white, fill: { color: C.navy } } },
        { text: '参数', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: '样本', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'PSNR-Y', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'SSIM / MUSIQ', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
      ],
      [
        { text: 'U-Net 等样本锚点', options: { bold: true, color: C.navy, fill: { color: C.tealBg } } },
        { text: '18.67M', options: { align: 'right', fill: { color: C.tealBg } } },
        { text: '328k', options: { align: 'right', fill: { color: C.tealBg } } },
        { text: '33.97', options: { bold: true, color: C.teal, align: 'right', fill: { color: C.tealBg } } },
        { text: '0.9221 / 53.88', options: { align: 'right', fill: { color: C.tealBg } } },
      ],
      ['Mamba-S2 (c96 等样本)', { text: '0.43M', options: { align: 'right' } }, { text: '328k', options: { align: 'right' } }, { text: '31.68 (-2.28)', options: { color: C.red, bold: true, align: 'right' } }, { text: '0.8906 / 40.22', options: { align: 'right' } }],
      ['Mamba-S2-L (扩宽 c128)', { text: '2.75M', options: { align: 'right' } }, { text: '717k', options: { align: 'right' } }, { text: '32.07', options: { align: 'right' } }, { text: '0.8992 / 43.34', options: { align: 'right' } }],
      ['Mamba-S1 (全分辨率)', { text: '0.43M', options: { align: 'right' } }, { text: '269k', options: { align: 'right' } }, { text: '32.57', options: { align: 'right' } }, { text: '0.9002 / 43.41', options: { align: 'right' } }],
      ['Mamba-S2 (4.7× 样本)', { text: '0.43M', options: { align: 'right' } }, { text: '1.54M', options: { align: 'right' } }, { text: '33.42', options: { color: C.amber, bold: true, align: 'right' } }, { text: '0.9128 / 51.38', options: { align: 'right' } }],
      [
        { text: 'VDSR 小参 CNN 锚点', options: { bold: true, color: C.blue } },
        { text: '0.59M', options: { bold: true, align: 'right' } },
        { text: '1.28M', options: { align: 'right' } },
        { text: '33.68', options: { bold: true, color: C.blue, align: 'right' } },
        { text: '0.9176 / 52.85', options: { align: 'right' } },
      ],
    ];
    s.addTable(mbRows, {
      x: 6.75,
      y: 1.48,
      w: 5.98,
      h: 2.55,
      fontFace: FONT,
      fontSize: 8.6,
      border: { pt: 0.5, color: C.line },
      valign: 'middle',
      colW: [1.85, 0.72, 0.68, 1.18, 1.55],
    });

    addCard(s, 6.75, 4.18, 5.98, 1.48, {
      title: 'Mamba 退场的三项实证依据',
      body: '1. 质量：328k 落后 -2.28 dB；喂至 4.7× 样本（1.54M）仍低于 0.59M 浅层卷积 VDSR（33.68 dB）。\n2. 算效：扫描核逐元素隐状态读写难走 Tensor Core（官核 MFU 下界 ≥3.6%，全分辨率 ~30 s/步，回退 50.3 GB OOM）。\n3. ROI：10.3 h 探索总投入（含源码编译与 8 臂矩阵）精度仍不及单臂 1.6 h Haar 方案。',
      accent: C.red,
      titleSize: 10.5,
      bodySize: 8.8,
    });

    s.addShape(pptx.ShapeType.rect, {
      x: 0.6,
      y: 5.82,
      w: 12.133,
      h: 1.1,
      fill: { color: C.surface },
      line: { color: C.line, width: 0.75 },
    });
    s.addText(
      '其余止损分支（390 对真实配对与单卡预算边界内）\n像素流匹配 26.79 dB · 潜空间流匹配 28.36 dB · 潜空间直回 31.12 dB（低于 Bicubic）· 高频流匹配 31.07 / 23.19 dB（采样随机漂移破坏对齐）· RealESRGAN 29.53 dB（平坦区噪放 18.8×）· 双路拆频 33.85 dB · 可靠性掩码 -0.0067 dB。',
      {
        x: 0.82,
        y: 5.94,
        w: 11.7,
        h: 0.86,
        fontFace: FONT,
        fontSize: 9.2,
        color: C.body,
        lineSpacingMultiple: 1.38,
        margin: 0,
      }
    );

    s.addNotes(
      '同样重要的是测清跑不通的路线。我们针对视觉 Mamba 构建了 8 组受控矩阵：光栅展开拉长了二维垂直近邻的序列距离；等 328k 样本下 Mamba-S2 落后 U-Net 2.28 dB，喂到 4.7 倍样本 1.54M 也仅 33.42 dB，仍不敌 0.59M 的浅层卷积 VDSR（33.68 dB）。硬件上扫描核以隐状态读写为主，官核 MFU 下界 ≥3.6%，全分辨率约 30 秒一步，纯 PyTorch 回退 50.3 GB OOM。连同像素/潜空间/高频流匹配、GAN 和双路拆频，在 390 对保真任务上均实证止损。'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 11: CROSS-SCALE, HONEST BOUNDARIES & CONCLUSION (Dark Editorial)
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    s.background = { color: C.navyDark };
    s.addShape(pptx.ShapeType.rect, {
      x: 0,
      y: 0,
      w: 13.333,
      h: 0.06,
      fill: { color: C.gold },
      line: { type: 'none' },
    });

    s.addText('10 · 跨尺度边界、诚实局限与总结', {
      x: 0.65,
      y: 0.28,
      w: 8.0,
      h: 0.28,
      fontFace: MONO,
      fontSize: 10,
      bold: true,
      color: C.gold,
      margin: 0,
    });
    s.addText('让算子的二维几何先验、频域目标与硬件形态彼此对齐', {
      x: 0.65,
      y: 0.6,
      w: 12.0,
      h: 0.5,
      fontFace: FONT,
      fontSize: 23,
      bold: true,
      color: C.white,
      margin: 0,
    });

    // Top 3 cross-scale cards
    const scales = [
      { sc: '×2 尺度（主战场）', val: '34.46 dB', ref: '参考带 34.4–35.7 dB', desc: '稳步落入 0.3–0.4 px 参考区间（最优 λ = 8）', col: C.gold },
      { sc: '×3 尺度（明确余量）', val: '31.13 dB', ref: '+0.3 px 参考 ~32.0 dB', desc: '尚留约 0.87 dB 优化空间（最优 λ 漂移至 2）', col: '67E8F9' },
      { sc: '×4 尺度（紧贴参考）', val: '29.51 dB', ref: '+0.3 px 参考 ~29.5 dB', desc: '紧贴参考值；λ 呈 8→2→5 漂移，待自适应设计', col: '93C5FD' },
    ];
    scales.forEach((sc, i) => {
      const x = 0.65 + i * 4.1;
      s.addShape(pptx.ShapeType.rect, {
        x,
        y: 1.38,
        w: 3.85,
        h: 1.62,
        fill: { color: C.navy },
        line: { color: '2A4E85', width: 0.85 },
      });
      s.addText(sc.sc, { x: x + 0.2, y: 1.52, w: 3.45, h: 0.26, fontFace: FONT, fontSize: 10, color: 'BFDBFE', bold: true, margin: 0 });
      s.addText(sc.val, { x: x + 0.2, y: 1.82, w: 2.0, h: 0.42, fontFace: MONO, fontSize: 22, bold: true, color: sc.col, margin: 0 });
      s.addText(sc.ref, { x: x + 2.05, y: 1.94, w: 1.6, h: 0.26, fontFace: FONT, fontSize: 8.5, color: 'CBD5E1', align: 'right', margin: 0 });
      s.addText(sc.desc, { x: x + 0.2, y: 2.38, w: 3.45, h: 0.5, fontFace: FONT, fontSize: 9.2, color: 'CBD5E1', margin: 0 });
    });

    // Three summary columns: Proven / Boundaries / Next
    const cols = [
      {
        head: '已实证支持',
        items:
          '• Stride-1 保相位 (+0.55 dB) 远胜 4× 扩参 (+0.05 dB)\n• 损失端 Haar 解耦 (+0.13) + Muon (+0.15) + WD-DCP 构成双向频域闭环\n• U-Net 宽128 MFU 34.7% > DiT 30.8%，交付吞吐 7.4×，同预算快 ~25×\n• 零拷贝 memmap (3.1×) 与门禁实现 8/8 基线零报错复现',
      },
      {
        head: '审慎证据边界',
        items:
          '• 34.4–35.7 dB 为给定假设敏感度参考带，非绝对数学硬上界\n• 87/100 (p=1.31×10⁻¹⁴) 归属无投影 WaveSR vs SwinIR；WaveSR-L 不作纯容量归因\n• 投影步长 η=0.12 系测试集扫描点，待独立 16 对验证集复核\n• 负面结论限定于 390 对小样本与单卡预算，不否定大规模预训练潜力',
      },
      {
        head: '下一步推进',
        items:
          '• 独立 16 对验证集复核 WD-DCP 步长与核参数，消除后验选参风险\n• 针对 ×3 尚留的 0.87 dB 空间，设计尺度自适应小波权重 λ(s)\n• 补齐主交付模型 WaveSR 在典型实拍场景的整图与局部放大视觉对照\n• 在更大实拍配对集上检验可控高频细化与光学条件建模',
      },
    ];
    cols.forEach((col, i) => {
      const x = 0.65 + i * 4.1;
      s.addShape(pptx.ShapeType.rect, {
        x,
        y: 3.24,
        w: 3.85,
        h: 2.68,
        fill: { color: '133466' },
        line: { color: '2A4E85', width: 0.75 },
      });
      s.addText(col.head, {
        x: x + 0.2,
        y: 3.38,
        w: 3.45,
        h: 0.3,
        fontFace: FONT,
        fontSize: 12,
        bold: true,
        color: C.gold,
        margin: 0,
      });
      s.addText(col.items, {
        x: x + 0.2,
        y: 3.76,
        w: 3.45,
        h: 2.04,
        fontFace: FONT,
        fontSize: 9.0,
        color: 'E2E8F0',
        lineSpacingMultiple: 1.38,
        margin: 0,
      });
    });

    // Closing statement
    s.addText(
      '在数据与单卡预算受限的专用二维视觉逆问题中，Bitter Lesson 并非盲目扩容的借口：保相位结构（+0.55 dB）与硬件对齐比 4× 堆参（+0.05 dB）更具决定性。',
      {
        x: 0.65,
        y: 6.18,
        w: 12.0,
        h: 0.56,
        fontFace: FONT,
        fontSize: 12.5,
        bold: true,
        color: C.gold,
        align: 'center',
        margin: 0,
      }
    );
    s.addText('正文接续：DiT / Mamba 真实输出 → 已发表基线实拍对比 → 12 组统一协议全局结果', {
      x: 0.65,
      y: 6.94,
      w: 9.5,
      h: 0.28,
      fontFace: FONT,
      fontSize: 9.5,
      color: '94A3B8',
      margin: 0,
    });
    s.addText(`11 / ${TOTAL}`, {
      x: 11.4,
      y: 6.94,
      w: 1.33,
      h: 0.28,
      fontFace: MONO,
      fontSize: 9,
      color: '94A3B8',
      align: 'right',
      margin: 0,
    });

    s.addNotes(
      '最后看跨尺度与边界：×2 和 ×4 均已贴近 0.3 px 错位参考，唯独 ×3 留着约 0.87 dB 优化空间且最优 λ 呈 8→2→5 漂移。我们明确标出三项审慎边界和下一步工作。核心结论：在固定数百对实拍数据与单卡预算下，让算子的二维几何先验、频域目标与硬件形态对齐，远比盲目扩容更值钱。谢谢大家，欢迎提问！'
    );
  }

  // ------------------------------------------------------------------
  // SLIDE 12: Q&A APPENDIX A — PROTOCOL & REPRODUCIBILITY
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      'Q&A 备查附录 A · 评测协议与复现入口',
      '严格无泄漏数据划分、A-strict 全图协议与核心复现命令',
      '提交基线 fa57004 · 单一真相源：docs/results/RESULT_LEDGER.md 与 docs/INFRA.md',
      14,
      true
    );

    addCard(s, 0.6, 1.54, 5.85, 5.26, {
      title: 'RealSR V3 ×2 数据流与 A-strict 评测契约',
      body:
        '1. 三集物理隔离\n   406 对官方训练图划出 16 对作早停验证，390 对更新权重；100 对官方测试集（Canon 50 + Nikon 50）全程隔离。\n\n2. 切片与推理滑窗\n   训练采 64×64 → 128×128 切片配 D4 八重增广；推理按 modcrop4 裁剪，统一 tile=64 / pad=16 重叠拼接。\n\n3. 指标对齐官方 MATLAB Test.m\n   • PSNR-Y：BT.601 limited-range Y（16–235, uint8），整图不裁边 (shave=0)\n   • SSIM-Y：同口径去外围 5 px 边界；PSNR-RGB：全彩整图计算\n   • 拒绝跨协议混比：局部裁块/不同去边可引入 0.4–1.0 dB 偏移，故全部 7 个外部基线均以官方源码同协议重训实测。\n\n4. 关键代码索引\n   model_factory.py (strict=True) · eval_official.py · oracle.py · decoded.py · test_wd_dcp.py · bench_mfu2.py · bench_mamba.py',
      accent: C.navy,
      bodySize: 9.5,
    });

    // Dark code block on right
    s.addShape(pptx.ShapeType.rect, {
      x: 6.68,
      y: 1.54,
      w: 6.05,
      h: 5.26,
      fill: { color: '111827' },
      line: { color: '334155', width: 0.75 },
    });
    s.addText('核心复现命令（训练 / 官方评测 / 诊断 / MFU）', {
      x: 6.92,
      y: 1.72,
      w: 5.6,
      h: 0.3,
      fontFace: FONT,
      fontSize: 11,
      bold: true,
      color: C.gold,
      margin: 0,
    });
    const cmd = [
      '# 1. 训练主交付模型 WaveSR (18.67M, Stride-1, Haar λ=8 + 4-Shift, Muon)',
      'python -m diffusion.train_pixel --data-root "data/RealSR(V3)" \\',
      '  --backbone unet --size S --base 64 --mult 1,2,4,4 --num-res 2 \\',
      '  --attn-levels 2,3 --native-lr 0 --objective reg --residual 1 \\',
      '  --scale 2 --lr-patch 64 --batch 128 --amp \\',
      '  --optimizer muon --muon-lr 5e-3 --muon-momentum 0.95 \\',
      '  --dwt-loss --dwt-weight 8 --dwt-levels 2 --dwt-shift 4 \\',
      '  --ema 0.999 --steps 10000 --init <BSRGAN_CKPT>',
      '',
      '# 2. 统一 A-strict 全图评测 (+WD-DCP + D4-TTA -> 34.46 dB)',
      'python -m diffusion.eval_official --ckpt <CKPT> --mode pixel \\',
      '  --objective reg --tile 64 --pad 16 --tile-batch 128 \\',
      '  --dcp 1 --dcp-eta 0.12 --dcp-sigma 0.6 --dcp-decay 0.0 --tta --iqa',
      '',
      '# 3. 免训练三墙误差分解与 RTX 4090 MFU 复现',
      'python -m diffusion.oracle --scale 2 --data-root "data/RealSR(V3)"',
      'python docs/bench_mfu2.py --peak 165.2e12 --iters 20 --warmup 8',
    ].join('\n');
    s.addText(cmd, {
      x: 6.92,
      y: 2.12,
      w: 5.6,
      h: 4.5,
      fontFace: MONO,
      fontSize: 8.2,
      color: 'E2E8F0',
      lineSpacingMultiple: 1.35,
      margin: 0,
    });

    s.addNotes('Q&A 备查附录 A：用于回答数据划分、A-strict 协议细节及一键复现命令。');
  }

  // ------------------------------------------------------------------
  // SLIDE 13: Q&A APPENDIX B — STAGE A CONVERGENCE & VISUAL ZOOM
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      'Q&A 备查附录 B · 原型机制收敛与视觉对比',
      '零初始化消除冷启动跌落，典型实拍场景边缘锯齿明显改善',
      '阶段 A 本地留存原型检查点定性佐证（声明：仅作机制验证，不替代正文 WaveSR 100 对定量评价）',
      15,
      true
    );

    addFittedImage(s, 'fig7_train_loss_curves.png', 0.6, 1.5, 5.95, 3.85, true);
    addFittedImage(s, 'fig8_visual_comparison.png', 6.75, 1.5, 5.98, 3.85, true);

    addCard(s, 0.6, 5.5, 5.95, 1.42, {
      title: '左图 · 真实日志收敛轨迹（消除冷启动崩塌）',
      body: '无零初始化头的标准 SwinIR（3.96M）训练初期验证 PSNR 骤跌至 26.69 dB；加入零初始化残差头后，第 0 步稳站 31.73 dB Bicubic 地板并平稳上升至 32.78 dB。',
      accent: C.navy,
      bodySize: 9.2,
    });
    addCard(s, 6.75, 5.5, 5.98, 1.42, {
      title: '右图 · 144×144 局部特写（锯齿与振铃抑制）',
      body: 'Canon_003 菜单文字（RGB +2.40 dB）、Canon_019 树梢松针（+2.24 dB）、Nikon_003 金属铁栅栏（+1.61 dB）在保几何结构的同时显著抑制锯齿与过冲振铃。',
      accent: C.teal,
      bodySize: 9.2,
    });

    s.addNotes('Q&A 备查附录 B：展示阶段 A 原型零初始化收敛曲线与典型实拍 144×144 局部放大特写。');
  }

  // ------------------------------------------------------------------
  // SLIDE 14: MAIN RESULTS — FULL 12-MODEL LEDGER & TEAM
  // ------------------------------------------------------------------
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '正文 · 全局量化对比 · 12 组模型',
      '统一 A-strict 协议下 12 组模型完整指标对比',
      'PSNR 保留 2 位小数、SSIM 保留 4 位小数 · 明确区分零预训练、3.2M 预训练与跨预算扩展',
      13,
      false
    );

    const ledgerRows = [
      [
        { text: '模型架构与配置', options: { bold: true, color: C.white, fill: { color: C.navy } } },
        { text: '参数', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: '预训练 / 真实', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'center' } },
        { text: '工时', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'Y (raw / +TTA)', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'RGB', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'SSIM-Y', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        { text: 'MUSIQ', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
      ],
      ['Bicubic ×2（插值地板）', { text: '—', options: { align: 'right' } }, { text: '—', options: { align: 'center' } }, { text: '—', options: { align: 'right' } }, { text: '31.73 / —', options: { align: 'right' } }, { text: '30.01', options: { align: 'right' } }, { text: '0.8876', options: { align: 'right' } }, { text: '39.40', options: { align: 'right' } }],
      ['EDSR-baseline [CVPRW 17]', { text: '1.37M', options: { align: 'right' } }, { text: '0 / 1.28M', options: { align: 'center' } }, { text: '0.2h', options: { align: 'right' } }, { text: '33.49 / 33.53', options: { align: 'right' } }, { text: '31.72', options: { align: 'right' } }, { text: '0.9155', options: { align: 'right' } }, { text: '51.49', options: { align: 'right' } }],
      ['HAT-L [CVPR 23] (早停)', { text: '40.70M', options: { align: 'right' } }, { text: '0 / 0.20M', options: { align: 'center' } }, { text: '6.5h', options: { align: 'right' } }, { text: '33.55 / 33.59', options: { align: 'right' } }, { text: '31.78', options: { align: 'right' } }, { text: '0.9173', options: { align: 'right' } }, { text: '51.92', options: { align: 'right' } }],
      ['VDSR [CVPR 16]', { text: '0.59M', options: { align: 'right' } }, { text: '0 / 1.28M', options: { align: 'center' } }, { text: '0.5h', options: { align: 'right' } }, { text: '33.62 / 33.68', options: { align: 'right' } }, { text: '31.75', options: { align: 'right' } }, { text: '0.9176', options: { align: 'right' } }, { text: '52.85', options: { align: 'right' } }],
      ['RCAN [ECCV 18]', { text: '15.44M', options: { align: 'right' } }, { text: '0 / 1.28M', options: { align: 'center' } }, { text: '2.7h', options: { align: 'right' } }, { text: '33.78 / 33.85', options: { align: 'right' } }, { text: '32.07', options: { align: 'right' } }, { text: '0.9208', options: { align: 'right' } }, { text: '53.95', options: { align: 'right' } }],
      ['RDN-B [CVPR 18]', { text: '22.12M', options: { align: 'right' } }, { text: '0 / 1.28M', options: { align: 'center' } }, { text: '3.2h', options: { align: 'right' } }, { text: '33.91 / 33.98', options: { align: 'right' } }, { text: '32.21', options: { align: 'right' } }, { text: '0.9227', options: { align: 'right' } }, { text: '54.74', options: { align: 'right' } }],
      ['SRFormer [ICCV 23]', { text: '10.40M', options: { align: 'right' } }, { text: '0 / 1.28M', options: { align: 'center' } }, { text: '28.2h', options: { align: 'right' } }, { text: '33.87 / 34.00', options: { align: 'right' } }, { text: '32.25', options: { align: 'right' } }, { text: '0.9245', options: { align: 'right' } }, { text: '54.67', options: { align: 'right' } }],
      ['SwinIR-classical [ICCVW 21]', { text: '11.75M', options: { align: 'right' } }, { text: '0 / 1.06M', options: { align: 'center' } }, { text: '6.3h', options: { align: 'right' } }, { text: '33.97 / 34.02', options: { align: 'right' } }, { text: '32.27', options: { align: 'right' } }, { text: '0.9230', options: { align: 'right' } }, { text: '54.57', options: { align: 'right' } }],
      [
        { text: 'U-Net 基线 (AdamW+L1)', options: { bold: true, color: C.blue } },
        { text: '18.67M', options: { align: 'right' } },
        { text: '0 / 1.28M', options: { align: 'center' } },
        { text: '1.6h', options: { bold: true, color: C.teal, align: 'right' } },
        { text: '34.03 / 34.17', options: { bold: true, color: C.blue, align: 'right' } },
        { text: '32.39', options: { align: 'right' } },
        { text: '0.9253', options: { align: 'right' } },
        { text: '54.91', options: { align: 'right' } },
      ],
      ['WaveSR 无投影版', { text: '18.67M', options: { align: 'right' } }, { text: '3.2M / 1.28M', options: { align: 'center' } }, { text: '6.1h*', options: { align: 'right' } }, { text: '34.31 / 34.41', options: { bold: true, align: 'right' } }, { text: '32.64', options: { align: 'right' } }, { text: '0.9285', options: { align: 'right' } }, { text: '55.96', options: { bold: true, align: 'right' } }],
      [
        { text: 'WaveSR 主交付 (+WD-DCP+TTA)', options: { bold: true, color: C.navy, fill: { color: C.tealBg } } },
        { text: '18.67M', options: { bold: true, align: 'right', fill: { color: C.tealBg } } },
        { text: '3.2M / 1.28M', options: { align: 'center', fill: { color: C.tealBg } } },
        { text: '6.1h*', options: { align: 'right', fill: { color: C.tealBg } } },
        { text: '34.38 / 34.46', options: { bold: true, color: C.teal, align: 'right', fill: { color: C.tealBg } } },
        { text: '32.69', options: { bold: true, align: 'right', fill: { color: C.tealBg } } },
        { text: '0.9284', options: { bold: true, align: 'right', fill: { color: C.tealBg } } },
        { text: '55.44', options: { align: 'right', fill: { color: C.tealBg } } },
      ],
      ['WaveSR-L 跨预算参考', { text: '41.19M', options: { align: 'right' } }, { text: '0 / 2.88M', options: { align: 'center' } }, { text: '—', options: { align: 'right' } }, { text: '34.45 / 34.54', options: { align: 'right' } }, { text: '32.77', options: { align: 'right' } }, { text: '0.9294', options: { align: 'right' } }, { text: '55.52', options: { align: 'right' } }],
    ];
    s.addTable(ledgerRows, {
      x: 0.6,
      y: 1.48,
      w: 12.133,
      h: 4.18,
      fontFace: FONT,
      fontSize: 8.4,
      border: { pt: 0.5, color: C.line },
      valign: 'middle',
      colW: [3.2, 1.0, 1.55, 0.85, 1.85, 1.05, 1.3, 1.333],
    });

    // Team division strip
    s.addShape(pptx.ShapeType.rect, {
      x: 0.6,
      y: 5.82,
      w: 12.133,
      h: 1.12,
      fill: { color: C.surface },
      line: { color: C.line, width: 0.75 },
    });
    s.addText('小组成员分工', {
      x: 0.82,
      y: 5.92,
      w: 3.0,
      h: 0.24,
      fontFace: FONT,
      fontSize: 9.8,
      bold: true,
      color: C.navy,
      margin: 0,
    });
    s.addText(
      '肖阳：整体架构与解析推导、模型与零拷贝管线/门禁实现、Haar/Muon/WD-DCP 开发、7 基线重训、误差诊断与汇报制作   |   谢志得：提供 RTX 4090 48 GB 核心算力与评测环境、前期路线论证\n曲泽阳：网络结构对比分析与超参数调优探讨、收敛稳定性与高频细节优化   |   房天乐：RealSR 样本划分校验、多组评测数据核对与报告排版校对',
      {
        x: 0.82,
        y: 6.2,
        w: 11.7,
        h: 0.65,
        fontFace: FONT,
        fontSize: 8.8,
        color: C.body,
        lineSpacingMultiple: 1.38,
        margin: 0,
      }
    );

    s.addNotes('正文最后一页：12 组模型在统一 A-strict 协议下的全量指标与预算分层。');
  }

  // Main-body visual comparison: current WaveSR versus the DiT and Mamba checkpoints.
  {
    const s = pptx.addSlide();
    addHeader(
      s,
      '正文 · DiT / Mamba 真实图像对比',
      '同一张 RealSR 测试图：WaveSR 细节恢复优于 DiT 与 Mamba',
      'Canon_045 · 同一 ×2 输入 · 局部放大 · 100 对官方评测 checkpoint',
      14,
      false
    );
    s.addImage({
      path: path.join(PUB_FIGS, 'ppt_charts', 'wavesr_visual_best_canon045.png'),
      ...fitBox(path.join(PUB_FIGS, 'ppt_charts', 'wavesr_visual_best_canon045.png'), 0.58, 1.48, 12.17, 5.34),
    });
    s.addNotes('同一真实测试图的局部视觉对比。WaveSR / DiT / Mamba 的单图 PSNR-Y 分别为 33.60 / 32.37 / 31.61 dB。');
  }

  // Main-body visual outputs from retrained published SR baselines.
  {
    const s = pptx.addSlide();
    const imagePath = path.join(PUB_FIGS, 'ppt_charts', 'published_baselines_visual_canon045.png');
    addHeader(
      s,
      '正文 · 已发表基线实拍对比',
      '经典超分基线在同一真实测试图上的输出',
      'EDSR · VDSR · RCAN · RDN · SwinIR · HAT-L · SRFormer · WaveSR',
      15,
      false
    );
    s.addImage({ path: imagePath, ...fitBox(imagePath, 0.58, 1.48, 12.17, 5.34) });
    s.addNotes('官方架构代码重训并在 Canon_045 同图上使用 D4 TTA 推理；数字为单图 PSNR-Y，正式比较仍以 100 对汇总表为准。');
  }

  // Keep global metrics and visual comparisons in the main body, before Q&A appendices.
  const bodyAndAppendixOrder = [
    ...Array.from({ length: 10 }, (_, i) => i),
    14, // WaveSR vs DiT / Mamba visual comparison
    15, // Published-baseline visual comparison
    12, // Full global 12-model comparison table
    10, // Q&A appendix A
    11, // Q&A appendix B
    13, // Q&A appendix D
  ];
  pptx._slides = bodyAndAppendixOrder.map((index) => pptx._slides[index]);

  const outPath = path.join(ROOT, 'RealSR_真实超分_论文汇报.pptx');
  await pptx.writeFile({ fileName: outPath });
  console.log('Generated PPTX:', outPath, fs.statSync(outPath).size, 'bytes');
}

// ============================================================================
// PART 2: BUILD REFINED ACADEMIC EXPERIMENT REPORT DOCX
// ============================================================================
async function buildDocx() {
  const FONT_CN = 'Microsoft YaHei';
  const FONT_CODE = 'Consolas';

  const h1 = (text) =>
    new Paragraph({
      heading: HeadingLevel.HEADING_1,
      spacing: { before: 280, after: 120 },
      border: { bottom: { color: 'D8DEE6', space: 4, style: BorderStyle.SINGLE, size: 6 } },
      children: [new TextRun({ text, font: FONT_CN, size: 28, bold: true, color: '0F2D5C' })],
    });

  const h2 = (text) =>
    new Paragraph({
      heading: HeadingLevel.HEADING_2,
      spacing: { before: 200, after: 80 },
      children: [new TextRun({ text, font: FONT_CN, size: 23, bold: true, color: '1E4FA8' })],
    });

  const p = (text, { bold = false, italic = false, color = '1F2937', size = 20, spaceAfter = 110, align = AlignmentType.LEFT } = {}) =>
    new Paragraph({
      alignment: align,
      spacing: { after: spaceAfter, line: 340 },
      children: [new TextRun({ text, font: FONT_CN, size, bold, italics: italic, color })],
    });

  const bullet = (lead, body) =>
    new Paragraph({
      spacing: { after: 80, line: 320 },
      indent: { left: 320, hanging: 180 },
      children: [
        new TextRun({ text: '•  ', font: FONT_CN, size: 20, bold: true, color: '0F766E' }),
        new TextRun({ text: lead, font: FONT_CN, size: 20, bold: true, color: '0F2D5C' }),
        new TextRun({ text: body, font: FONT_CN, size: 20, color: '1F2937' }),
      ],
    });

  const eq = (formula, num) =>
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 100, after: 120 },
      shading: { type: ShadingType.CLEAR, fill: 'F3F5F8' },
      border: {
        top: { color: 'D8DEE6', style: BorderStyle.SINGLE, size: 4 },
        bottom: { color: 'D8DEE6', style: BorderStyle.SINGLE, size: 4 },
      },
      children: [
        new TextRun({ text: `  ${formula}    `, font: FONT_CODE, size: 19, bold: true, color: '0F2D5C' }),
        new TextRun({ text: `(${num})`, font: FONT_CODE, size: 18, color: '64748B' }),
      ],
    });

  const makeTable = (headers, rows, alignments = []) => {
    const borderSpec = { style: BorderStyle.SINGLE, size: 4, color: 'D8DEE6' };
    const cellBorders = { top: borderSpec, bottom: borderSpec, left: borderSpec, right: borderSpec };

    const headerRow = new TableRow({
      tableHeader: true,
      children: headers.map(
        (h, i) =>
          new TableCell({
            shading: { type: ShadingType.CLEAR, fill: '0F2D5C' },
            borders: cellBorders,
            margins: { top: 80, bottom: 80, left: 100, right: 100 },
            children: [
              new Paragraph({
                alignment: alignments[i] || AlignmentType.LEFT,
                children: [new TextRun({ text: h, font: FONT_CN, size: 17, bold: true, color: 'FFFFFF' })],
              }),
            ],
          })
      ),
    });

    const dataRows = rows.map((r, rIdx) => {
      const highlight = r.__highlight;
      const cells = Array.isArray(r) ? r : r.cells;
      const fill = highlight ? 'EDF7F6' : rIdx % 2 === 1 ? 'F8FAFC' : 'FFFFFF';
      return new TableRow({
        children: cells.map(
          (val, i) =>
            new TableCell({
              shading: { type: ShadingType.CLEAR, fill },
              borders: cellBorders,
              margins: { top: 65, bottom: 65, left: 100, right: 100 },
              children: [
                new Paragraph({
                  alignment: alignments[i] || AlignmentType.LEFT,
                  children: [
                    new TextRun({
                      text: String(val),
                      font: /^[0-9+\-–.~≥×%/ ]+( dB| h|M)?$/.test(String(val)) ? FONT_CODE : FONT_CN,
                      size: 16.5,
                      bold: Boolean(highlight),
                      color: highlight ? '0F2D5C' : '1F2937',
                    }),
                  ],
                }),
              ],
            })
        ),
      });
    });

    return new Table({
      width: { size: 100, type: WidthType.PERCENTAGE },
      rows: [headerRow, ...dataRows],
    });
  };

  const figure = (filename, caption, targetWidthPx = 600) => {
    const imgPath = path.join(FIGS, filename);
    const { ratio } = pngSize(imgPath);
    const width = targetWidthPx;
    const height = Math.round(width / ratio);
    return [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 140, after: 60 },
        children: [
          new ImageRun({
            data: fs.readFileSync(imgPath),
            transformation: { width, height },
            type: 'png',
          }),
        ],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 160 },
        children: [new TextRun({ text: caption, font: FONT_CN, size: 17, italics: true, color: '475569' })],
      }),
    ];
  };

  const doc = new Document({
    styles: {
      default: {
        document: {
          run: { font: FONT_CN, size: 20, color: '1F2937' },
        },
      },
    },
    sections: [
      {
        properties: {
          page: {
            margin: { top: 1080, bottom: 1080, left: 1120, right: 1120 },
          },
        },
        children: [
          // Title block
          new Paragraph({
            spacing: { after: 60 },
            children: [
              new TextRun({
                text: 'COMPUTER VISION 课程项目实验报告  ·  REALSR V3 ×2',
                font: FONT_CODE,
                size: 17,
                bold: true,
                color: '0F766E',
              }),
            ],
          }),
          new Paragraph({
            spacing: { after: 100 },
            children: [
              new TextRun({
                text: '面向二维物理逆问题的真实图像超分辨率重建：WaveSR 架构设计与单卡工程实践',
                font: FONT_CN,
                size: 34,
                bold: true,
                color: '0F2D5C',
              }),
            ],
          }),
          new Paragraph({
            spacing: { after: 180 },
            border: { bottom: { color: '0F2D5C', space: 8, style: BorderStyle.SINGLE, size: 12 } },
            children: [
              new TextRun({
                text: '团队成员：肖阳、谢志得、曲泽阳、房天乐    |    提交日期：2026 年 11 月    |    代码基准提交：fa57004',
                font: FONT_CN,
                size: 18,
                color: '475569',
              }),
            ],
          }),

          // Abstract
          h1('摘要'),
          p(
            '真实相机变焦拍摄的超分辨率问题不同于已知双三次核的合成超分：双焦段实拍同时引入空间非平稳点扩散函数（PSF）、微弱传感器散粒噪声，以及光学配准后残余的亚像素级局部错位。本实验以 RealSR V3 ×2 为研究对象，遵循“退化误差诊断 → 模型空间与频域设计 → 单卡 Infra 工程 → 同协议对照与负面边界检验”的研究路径，在 390 对真实训练样本与单卡 RTX 4090（48 GB）约束下，交付轻量残差模型 WaveSR（18.67M 参数）。'
          ),
          p(
            '在严格隔离的官方全图评测协议（100 对测试集、BT.601 limited-range Y 与全彩 RGB、无裁边 PSNR）下，WaveSR（Stride-1 残差 U-Net + 训练端 2 级正交 Haar 高频监督与 4 向循环平移 + Muon 正交优化 + 推理端免训练小波一致性投影 WD-DCP 与 D4 八重自集成）取得 PSNR-Y 34.46 dB、PSNR-RGB 32.69 dB、SSIM-Y 0.9284、DISTS 0.1138、MUSIQ 55.44、MANIQA 0.3470。较双三次插值提升 +2.73 dB，领先同协议原码重训的 7 个经典基线（较最强外部基线 SwinIR-classical 高 +0.44 dB；无投影版达 34.41 dB，逐图 87 胜 13 负，p = 1.31×10⁻¹⁴）。'
          ),
          bullet('误差溯源先于架构改动：', '免训练三墙分解与频谱/网格诊断表明，传感器噪底（49.05 dB）非瓶颈，核心约束为 0.3–0.4 px 级非平滑斑块配准残差（参考带 34.4–35.7 dB）与集中在 1/4–1/2 最高倍频程的细节缺失（功率比 0.436）。'),
          bullet('空间尺度分工与全链路 Haar 正交分频：', '目标分辨率入口 Stride-1 单项提升 +0.55 dB（四倍扩参仅 +0.05 dB），由 c_l·s_l = 8192 解析导出 1:2:4:4 通道配比；训练补高频（损失解耦 34.31 dB 胜双路拆网 33.85 dB），推理端 WD-DCP 冻结高频（增量 0.000000）仅纠低频。'),
          bullet('RTX 4090 算效剖析与单卡 Infra 基建：', '建立统一 fwd+bwd 口径 Roofline 基准，通道对齐 U-Net 宽 128 达 34.7% MFU（高于 DiT-S 30.8%），交付宽 64 吞吐 233 vs 31.7 图/秒（7.4×），同 1.28M 预算快 SRFormer/HAT-L 约 25×；31.23 GB 零拷贝 memmap + OMP 线程锁将数据加载提速 3.1×，配合 tiling_gate 与幂等调度实现 8/8 基线零报错复现。'),
          bullet('负面路线实证边界：', '8 组受控矩阵证伪小样本 Mamba（328k 落后 -2.28 dB，4.7× 样本仍不敌 0.59M VDSR，官核 MFU ≥3.6% 下界，全分辨率 ~30 s/步）；像素/潜空间/高频流匹配与双路拆频架构均同协议止损。'),

          // Section 1
          h1('一、问题背景与研究主线'),
          p(
            '单幅图像超分辨率在已知双三次下采样核的合成设定下已趋于成熟，但真实相机实拍超分属于另一类二维物理逆问题。RealSR V3 通过单反相机切换焦距拍摄同一静态场景并经迭代像素配准获得成对样本，隐含随空间变化的光学 PSF、传感器随机散粒噪声以及景深微变残留的亚像素错位。在仅 390 对真实训练样本与单卡预算下，本项目按“先定量诊断退化 → 再匹配二维几何与频域先验 → 同步夯实单卡 Infra 基建 → 同协议全量验证与负面止损”组织完整证据链。'
          ),

          // Section 2
          h1('二、评测协议与退化误差诊断'),
          h2('2.1 数据划分与统一全图协议（A-strict）'),
          p(
            'RealSR V3（Cai et al., ICCV 2019）由 Canon 5D3 与 Nikon D810 实拍构成。×2 尺度含 406 训练对（物理划出 16 对作早停验证，390 对更新梯度）与全程隔离的 100 对官方测试集（Canon 50 + Nikon 50）。训练采样 64×64 → 128×128 切片配 D4 八重增广；推理按 modcrop4 裁剪，统一滑窗 tile=64 / pad=16。全部自研与重训基线严格对齐 MATLAB Test.m 协议（A-strict）：PSNR-Y 在 BT.601 limited-range Y（16–235, uint8）整图不裁边计算，SSIM-Y 去外围 5 px，PSNR-RGB 全彩整图计算，同步记录 DISTS 与 MUSIQ / MANIQA / NIQE。'
          ),
          h2('2.2 免训练三墙误差分解'),
          p(
            '我们在 diffusion/oracle.py 中直接对 100 对测试真值施加理想奈奎斯特低通截断、Donoho 小波 MAD 噪底估计与亚像素傅里叶相移，将均方误差一阶近似分解为带宽截断、传感器噪底与错位敏感度三项（忽略高阶交叉项，作为给定退化假设下的经验参考带而非绝对数学硬上界）：'
          ),
          eq('MSE_total ≈ E_null + E_noise + E_align', '1'),
          makeTable(
            ['误差分量与模拟条件', '测量方法与参数设定', '×2', '×3', '×4'],
            [
              ['传感器噪底 E_noise', 'Donoho 小波 MAD（σ ≈ 0.90/255）', '49.05 dB', '49.05 dB', '49.05 dB'],
              ['理想带限截断 E_null', '奈奎斯特带宽外理想低通截断', '40.65 dB', '34.55 dB', '31.27 dB'],
              ['带宽 + 噪声（无错位）', '理想配准下独立合成参考', '40.1 dB', '34.4 dB', '31.2 dB'],
              ['叠加 0.3 px 移位模拟', '亚像素傅里叶相移敏感度', '35.7 dB', '约 32.0 dB', '约 29.5 dB'],
              ['叠加 0.4 px 移位模拟', '0.4 px 配准残差敏感度', '34.4 dB', '—', '—'],
              { __highlight: true, cells: ['本实验实测最佳 PSNR-Y', '统一全图评测（100 对均值）', '34.46 / 34.54 dB', '31.13 dB', '29.51 dB'] },
            ],
            [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT]
          ),
          ...figure('fig2_ceiling_walls.png', '图 1：亚像素配准位移敏感度曲线（左）与跨尺度误差参考带及 WaveSR 实测对照（右）。', 595),

          h2('2.3 径向频谱缺口与局部斑块错位诊断'),
          bullet('缺口集中在 1/4–1/2 最高倍频程：', '1/64–1/8 功率谱比均 ≥1.007，中低频已收满；最外侧 1/4–1/2 功率比骤降至 0.436，纹理区最优线性增益 a* = 0.86 < 1，简单锐化反降纹理相关性（0.608→0.604）。'),
          bullet('非平滑斑块配准残差：', '标定估计器噪底 RMSE ≈ 0.018 px 后，4×4 网格残差 0.23–0.28 px，加密至 8×8 反而升至 0.476 px（噪底的 27.3×）且径向斜率统计量由 +2.27~+2.29 反转为 -0.56，表明系景深与局部对焦主导的非平滑斑块错位。'),
          ...figure('fig6_spectral_geometry_diag.png', '图 2：径向功率谱比显示缺口集中于 1/4–1/2 最高倍频程（左）；加密局部网格揭示非平滑斑块配准残差（右）。', 595),

          // Section 3
          h1('三、模型设计：空间尺度分工与全链路 Haar 频域解耦'),
          h2('3.1 Stride-1 零初始化残差 U-Net 与 1:2:4:4 解析配比'),
          p(
            '交付骨干 WaveSR（18.67M 参数，4 级编解码）先将低清输入双三次对齐至目标高分网格，经 Stride-1 入口进入金字塔：浅层 128²/64² 部署规则 3×3 残差卷积与跳跃连接守住亚像素相位，深层 32²/16² 空间位置数缩减 16–64× 后引入自注意力聚合长程上下文，末端零初始化残差头保证第 0 步严守 31.73 dB 地板：'
          ),
          eq('ŷ = Bicubic(y_LR) + f_θ(Bicubic(y_LR))', '2'),
          p(
            '同 64 通道下仅将 Stride-2 改为 Stride-1 单项即提升 +0.55 dB（33.56→34.11 dB）；由 3×3 卷积的参数量、计算量与激活三重标度律及等算力约束 c_l·s_l = 8192 直接导出 1:2:4:4（64/128/256/256），使编码器前三级 FLOPs 均匀稳定于 30.8%，消除旧 1:1:2:8 将 91.4%（36.89M）参数挤在 16² 瓶颈层的冗余：'
          ),
          eq('P ∝ Σ c_l²,   F ∝ Σ c_l² s_l²,   M ∝ Σ c_l s_l²,   c_l · s_l ≈ 8192  ⇒  1:2:4:4', '3'),
          ...figure('fig1_arch_backbone.png', '图 3：WaveSR 主干架构（18.67M，Stride-1 目标分辨率入口、1:2:4:4 通道分工与零初始化全局残差）。', 540),

          h2('3.2 训练端正交 Haar 高频监督与 Muon 正交优化'),
          p(
            '针对相位不确定性下像素 L1/L2 抹平高频的问题，在像素 L1 外叠加 2 级正交 Haar 高频子带（LH/HL/HH，显式剔除 LL）L1 监督与 4 向二进循环平移集成（推理零开销消除 1 px 移位敏感）：'
          ),
          eq('L_total = ‖ŷ − y‖₁ + (λ/4) · Σ_{δ∈S₄} Σ_{j=1..2} Σ_{b∈{LH,HL,HH}} ‖W_{j,b}(T_δ ŷ) − W_{j,b}(T_δ y)‖₁   (λ=8)', '4'),
          bullet('损失端解耦胜于双路拆网：', '单路骨干+Haar 损失达 34.31 dB，强行拆分为高低频双分支切断跨尺度交互跌至 33.85 dB（-0.46 dB）；更复杂的 db2（34.27）、db4（34.26）与 DTCWT（34.15）均未超越紧支撑 Haar。'),
          bullet('Muon 二维权重正交更新：', '≥2D 权重采用 5 步 Newton-Schulz 正交化（lr=5e-3, mom=0.95），1D 保留 AdamW + EMA 0.999；零预训练同配方下独立提升 +0.15 dB（34.24→34.39 dB），叠加 BSRGAN 退化预训练（+0.09 dB）稳固先验。'),
          ...figure('fig_wavelet_loss_arch.png', '图 4：相位不确定平滑机理 (a)、2 级正交 Haar 高频 + 4 向平移监督 (b) 与损失解耦胜双路拆网对照 (c)。', 595),

          h2('3.3 推理端免训练小波一致性投影（WD-DCP）'),
          p(
            '推理阶段将同一组正交 Haar 基反向使用：计算模拟模糊下采样后的观测残差 Δ，在 1 级 Haar 域令高频回代系数严格置零（α_HF = 0），仅以 η = 0.12 将低频 LL 残差回代以对齐全局亮度与色彩：'
          ),
          eq('δ = IDWT([ DWT(Δ)_LL,  α_HF · DWT(Δ)_HF ]),   Δ = η · Up(Down(x̂ * G_σ) − y_LR),   α_HF = 0', '5'),
          p(
            '单元测试（scripts/test_wd_dcp.py）确认所用 Haar 分解下高频增量严格为 0.000000。结合 D4 八重自集成（TTA），WaveSR 由 34.31 递进至 34.38（+WD-DCP）并达到 34.46 dB（+WD-DCP+TTA），全参考失真 DISTS 降低 2.1% 至 0.1138。'
          ),
          ...figure('fig_wddcp_infer.png', '图 5：WD-DCP 推理端低频一致性投影路径（α_HF = 0 冻结高频支路，仅修正 LL 低频残差）。', 430),

          // Section 4
          h1('四、系统与 Infra 工程实践'),
          h2('4.1 RTX 4090 Roofline 诊断与统一口径 MFU 剖析'),
          p(
            '为纠正早期混用 forward-only 探针与完整训练步导致的 3× 统计失真，本文在 RTX 4090（48 GB，BF16 稠密峰值 165.2 TFLOPS，带宽 1008 GB/s，拐点 I★ ≈ 164 FLOP/byte）上全线统一为完整训练步（fwd + bwd + opt.step，BF16 autocast）与 FlopCounterMode 真机实测：'
          ),
          makeTable(
            ['骨干与实测配置（fwd+bwd）', '参数量', 'batch', '训练 GFLOP/图', 'TFLOPS', 'MFU', '吞吐 / 硬件机制'],
            [
              ['U-Net 宽32 (Stride-1)', '4.99M', '64', '37.2', '15.3', '9.3%', '窄通道 GEMM K=32 降效 (-59%)'],
              ['U-Net 宽40 (Stride-1)', '7.58M', '64', '57.0', '18.9', '11.5%', '随通道增宽单调爬升'],
              ['U-Net 宽48 (Stride-1)', '10.73M', '64', '81.0', '23.3', '14.1%', 'Tensor Core 对齐改善'],
              { __highlight: true, cells: ['WaveSR 宽64（主交付）', '18.67M', '64', '141.6', '33.1', '20.0%', '233 img/s（bs128 交付态 213 img/s）'] },
              { __highlight: true, cells: ['U-Net 宽128（对齐对照）', '72.53M', '32', '551.8', '57.4', '34.7%', '128 对齐消除核降级，算力提 1.8×'] },
              ['DiT-S (HR128, patch=2)', '34.0M', '16', '1604.6', '50.8', '30.8%', '31.7 img/s；64% 耗在 4096-token n²'],
              ['Mamba-S1 (官方融合核)', 'bench (d96)', '16', '190.0', '≥5.9', '≥3.6%', '下界（未计扫描 FLOPs）；状态访存'],
              ['Mamba-S1 (纯 PyTorch 回退)', 'bench (d96)', '1', '314.0', '0.1', '~0.1%', '50.3 GB（bs>1 即 OOM）'],
            ],
            [AlignmentType.LEFT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.LEFT]
          ),
          bullet('制约因素在单层 GEMM 宽度而非显存带宽：', 'WaveSR（12,422）与 DiT-S（1,962）模型级算术强度均远超拐点 164；宽 32 单级前向算力跌 59% 反慢 2.6×，宽 128 对齐后 MFU 跃升至 34.7%（反超 DiT-S 30.8%）。'),
          bullet('硬件利用率与任务效率分读：', 'DiT-S 将 64% 算力耗于全分辨率二次注意力（1604.6 vs 141.6 GFLOP/图）；交付宽 64 实测训练吞吐 233 vs 31.7 图/秒（7.4×），同 1.28M 样本预算仅需 1.6 h，较 SRFormer（28.2 h）与 HAT-L（满额预估 39.9 h）快约 25×。'),
          ...figure('fig_roofline_unet_shape.png', '图 6：RTX 4090 Roofline 计算受限诊断（左）与 1:2:4:4 解析配比消除 L4 参数堆砌（右）。', 595),

          h2('4.2 零拷贝数据管线、门禁与幂等单卡调度'),
          bullet('零拷贝 memmap 与 OMP 线程锁（3.1×）：', '21 秒构建 31.23 GB / 4,562 张预解码 memmap 共享内存页消除 10.95 ms/项 PNG 解码；worker_init_fn 锁定 torch.set_num_threads(1) 消除 288 个 OMP 线程抢占 24 核造成的 14× 小卷积退化，加载吞吐由 84 跃升至 258 samples/s，启动日志强制校验命中率。'),
          bullet('显存 40 GB 吞吐拐点选批：', '实测超 ~40 GB 后超线性降速（bs 390→768 吞吐 1083→1067 反降），排程前用 probe_batches.sh 取 ≤40 GB 最优 batch 并跨架构锁死 1.28M 样本预算；计算受限正式臂禁用 grad-ckpt。'),
          bullet('分块一致性门禁（tiling_gate）与单一真相源：', '烧卡前强检整图 vs 拼图误差（≥30 dB，实测 45–59 dB），拦下 HAT win=16 边缘 72 崩溃与累加器遮蔽 Bug；解除三处硬编码 bicubic 残差导致的 -9 dB 静默错误，并以 diffusion/model_factory.py 强制 strict=True 加载与 eval_official BF16 批处理。'),
          bullet('幂等单卡串行调度：', '以 tmux + nohup setsid + wait_gpu(<2000 MiB) 与 eval.json 幂等 SKIP 实现 8/8 官方基线 2.5 天零报错全量复现，全部 156 份评测汇入 RESULT_LEDGER.md。'),

          // Section 5
          h1('五、实验结果、消融分析与负面路线检验'),
          h2('5.1 统一协议主结果：7 大经典基线阶梯对比'),
          makeTable(
            ['模型架构与配置', '参数量', '预训练 / 真实', '工时', 'PSNR-Y (raw/+TTA)', 'RGB', 'SSIM-Y', 'MUSIQ / MANIQA'],
            [
              ['Bicubic ×2（插值地板）', '—', '—', '—', '31.73 / —', '30.01', '0.8876', '39.40 / 0.2782'],
              ['EDSR-baseline [CVPRW 2017]', '1.37M', '0 / 1.28M', '0.2 h', '33.49 / 33.53', '31.72', '0.9155', '51.49 / 0.3223'],
              ['HAT-L [CVPR 2023] (早停)', '40.70M', '0 / 0.20M', '6.5 h', '33.55 / 33.59', '31.78', '0.9173', '51.92 / 0.3236'],
              ['VDSR [CVPR 2016]', '0.59M', '0 / 1.28M', '0.5 h', '33.62 / 33.68', '31.75', '0.9176', '52.85 / 0.3199'],
              ['RCAN [ECCV 2018]', '15.44M', '0 / 1.28M', '2.7 h', '33.78 / 33.85', '32.07', '0.9208', '53.95 / 0.3345'],
              ['RDN-B [CVPR 2018]', '22.12M', '0 / 1.28M', '3.2 h', '33.91 / 33.98', '32.21', '0.9227', '54.74 / 0.3409'],
              ['SRFormer [ICCV 2023]', '10.40M', '0 / 1.28M', '28.2 h', '33.87 / 34.00', '32.25', '0.9245', '54.67 / 0.3398'],
              ['SwinIR-classical [ICCVW 2021]', '11.75M', '0 / 1.06M', '6.3 h', '33.97 / 34.02', '32.27', '0.9230', '54.57 / 0.3387'],
              { __highlight: true, cells: ['U-Net 基线（AdamW+L1）', '18.67M', '0 / 1.28M', '1.6 h', '34.03 / 34.17', '32.39', '0.9253', '54.91 / 0.3415'] },
              ['WaveSR（无投影版）', '18.67M', '3.2M / 1.28M', '6.1 h*', '34.31 / 34.41', '32.64', '0.9285', '55.96 / 0.3533'],
              { __highlight: true, cells: ['WaveSR（+WD-DCP+TTA 交付）', '18.67M', '3.2M / 1.28M', '6.1 h*', '34.38 / 34.46', '32.69', '0.9284', '55.44 / 0.3470'] },
              ['WaveSR-L（跨预算参考）', '41.19M', '0 / 2.88M', '—', '34.45 / 34.54', '32.77', '0.9294', '55.52 / 0.3482'],
            ],
            [AlignmentType.LEFT, AlignmentType.RIGHT, AlignmentType.CENTER, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT]
          ),
          p('注：6.1 h 含 4.8 h BSRGAN 预训练与后训练全流程；零预训练 U-Net 单臂仅 1.4–1.6 h。无投影版 WaveSR (34.41 dB) 对 SwinIR-classical (34.02 dB) 逐图 87 胜 13 负（p = 1.31×10⁻¹⁴, t = +10.33）。', { size: 17, color: '475569', spaceAfter: 120 }),
          ...figure('fig3_official_ladder.png', '图 7：统一全图协议下 7 大经典基线、U-Net 基线与 WaveSR 方案定量阶梯对比。', 595),

          h2('5.2 可溯源单因子消融与容量饱和'),
          makeTable(
            ['消融对照组（单一控制组）', '基准 → 实验', 'ΔPSNR-Y', '机制归因'],
            [
              { __highlight: true, cells: ['Stride-2 → Stride-1 入口（64 通道）', '33.56 → 34.11', '+0.55 dB', '目标分辨率保相位，最大单项杠杆'] },
              ['Stride-2 (64ch) → Stride-1 (32ch)', '33.56 → 33.94', '+0.38 dB', '4.99M 轻量主干仍明显胜 18.68M 降采样版'],
              ['零预训练 → + BSRGAN 预训练', '34.11 → 34.20', '+0.09 dB', '合成退化先验独立收益'],
              ['零预训练 → + Haar 高频损失 (λ=5)', '34.11 → 34.24', '+0.13 dB', '局部正交高频子带监督独立收益'],
              ['零预训练 → 预训练 + Haar (λ=8)', '34.11 → 34.28', '+0.17 dB', '组合对照（非简单加和）'],
              { __highlight: true, cells: ['零预训练 AdamW → Muon 优化器', '34.24 → 34.39', '+0.15 dB', '二维权重正交更新独立收益'] },
              ['无循环平移 → + 4 向平移集成', '34.29 → 34.31', '+0.02 dB', '稳健支撑项（单前向 MUSIQ 56.02）'],
              ['扩容 18.7M (宽64) → 72.5M (宽128)', '34.11 → 34.16', '+0.05 dB', '5.0M→72.5M 累计 +0.21 dB，容量趋近饱和'],
            ],
            [AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.RIGHT, AlignmentType.LEFT]
          ),
          ...figure('fig4_ablation_mfu.png', '图 8：可溯源消融收益阶梯（左）与通道扩容 5M→72.5M 精度饱和 vs 4090 MFU 跃升曲线（右）。', 595),

          h2('5.3 WD-DCP 与感知—失真权衡'),
          makeTable(
            ['WaveSR 推理配置', 'PSNR-Y', 'DISTS ↓', 'NIQE ↓', 'MUSIQ ↑', 'MANIQA ↑'],
            [
              ['单次前向（无投影、无集成）', '34.31', '0.1162', '6.7289', '56.02', '0.3534'],
              ['+ WD-DCP (η=0.12) 单前向', '34.38', '0.1135', '6.6309', '55.51', '0.3472'],
              ['+ 8 重几何自集成 (TTA) 无投影', '34.41', '—', '—', '55.96', '0.3533'],
              { __highlight: true, cells: ['+ WD-DCP (η=0.12) + TTA（主交付）', '34.46', '0.1138', '6.6719', '55.44', '0.3470'] },
            ],
            [AlignmentType.LEFT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT]
          ),
          p('真实高清原图（GT）自身的 MANIQA 仅为 0.3273，低于多数重建输出（0.34–0.35），印证无参考指标对微锐化存在系统偏置，故本项目以保真指标与全参考感知失真 DISTS 为主判据。'),
          ...figure('fig5_tradeoff_wddcp.png', '图 9：RealSR ×2 感知—失真前沿与高保真簇局部放大（左），以及 WD-DCP 步长 η 灵敏度扫描（右）。', 595),

          h2('5.4 负面路线实证检验：Mamba 与生成式/拆频分支'),
          makeTable(
            ['受控实验模型', '架构与步长', '参数量', '样本预算', 'PSNR-Y', 'SSIM-Y', 'MUSIQ', 'MANIQA'],
            [
              ['U-Net（小样本锚点）', 'U-Net (Stride-1)', '18.67M', '188k', '33.25', '0.9102', '47.53', '0.301'],
              { __highlight: true, cells: ['U-Net（等样本锚点）', 'U-Net (Stride-1)', '18.67M', '328k', '33.97', '0.9221', '53.88', '0.332'] },
              ['U-Net（扩样本参考）', 'U-Net (Stride-1)', '18.67M', '439k', '34.04', '0.9231', '54.47', '0.336'],
              ['Mamba-S2（等样本对照）', 'Mamba (Stride-2, c96)', '0.43M', '328k', '31.68 (-2.28)', '0.8906', '40.22', '0.282'],
              ['Mamba-S2-L（扩宽 c128）', 'Mamba (Stride-2, c128)', '2.75M', '179k / 717k', '31.81 / 32.07', '0.8909 / 0.8992', '40.59 / 43.34', '0.283 / 0.292'],
              ['Mamba-S1（全分辨率）', 'Mamba (Stride-1, c96)', '0.43M', '269k', '32.57', '0.9002', '43.41', '0.289'],
              ['Mamba-S2（4.7× 样本）', 'Mamba (Stride-2, c96)', '0.43M', '1.54M', '33.42', '0.9128', '51.38', '0.311'],
              { __highlight: true, cells: ['VDSR [CVPR 2016] 小参对照', '浅层卷积 CNN', '0.59M', '1.28M', '33.68', '0.9176', '52.85', '0.320'] },
            ],
            [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.RIGHT, AlignmentType.CENTER, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT, AlignmentType.RIGHT]
          ),
          p(
            '等 328k 样本下 Mamba-S2 落后 U-Net -2.28 dB；喂至 4.7× 样本（1.54M）达 33.42 dB 仍低于 0.59M 浅层卷积 VDSR（33.68 dB），且官核 MFU 下界仅 ≥3.6%、全分辨率约 30 s/步、纯 PyTorch 回退 50.3 GB OOM。同期像素流匹配（26.79）、潜空间流匹配（28.36）、潜空间直回（31.12）、高频流匹配（31.07 / 23.19）、RealESRGAN（29.53，平坦区噪放 18.8×）与双路拆频（33.85）均在同口径下证伪止损。'
          ),
          ...figure('fig_negative_bars.png', '图 10：已检验负面分支与 Mamba 各构型相对 WaveSR 主线的 PSNR-Y 定量落差。', 470),

          h2('5.5 跨尺度验证（×2 / ×3 / ×4）'),
          p(
            '×2（34.46 dB）稳步进入 34.4–35.7 dB 参考带，×4（29.51 dB）紧贴 +0.3 px 参考（约 29.5 dB），而 ×3（31.13 dB）距参考（约 32.0 dB）尚留约 0.87 dB 优化空间，且最优小波权重在三档尺度间呈 λ = 8 / 2 / 5 漂移，后续需设计尺度自适应权重 λ(s)。'
          ),

          // Section 6
          h1('六、证据边界、复现入口与总结'),
          makeTable(
            ['维度', '本实验已实证支持的结论', '审慎边界（不向外过度外推）'],
            [
              ['主结果与预算分层', '零预训练 U-Net 基线胜全部 7 基线；WaveSR 达 34.46 dB', 'WaveSR 含 3.2M 预训练；WaveSR-L 同时改变参数/样本/光学条件，不作纯容量归因'],
              ['逐图显著性归属', '无投影 WaveSR vs SwinIR：87/100 胜，p = 1.31×10⁻¹⁴', '逐图明细仅归档于该对照，不直接外推至 +WD-DCP 或扩展版'],
              ['参考带与投影选参', '0.3–0.4 px 错位主导参考带；η=0.12 在 [0.10, 0.20] 稳健', '34.4–35.7 dB 为退化假设参考带非数学硬上界；η 待 16 对验证集复核'],
              ['架构与算效结论', '宽128 U-Net MFU 34.7% > DiT 30.8%；交付吞吐 7.4×；Mamba/流匹配失利', '限定于数百对实拍、单卡预算与所测配置，不否定大模型在海量预训练上的价值'],
            ],
            [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT]
          ),
          p(
            '从方法论看，在数据固定（数百对实拍）与单卡预算受限的专用二维重建任务中，Stride-1 保相位提升 +0.55 dB 而四倍扩参仅 +0.05 dB，说明让算子几何先验、频域目标与硬件计算形态对齐比盲目扩容更具决定性。核心复现命令与 156 份实验总账完整归档于仓库提交 fa57004（diffusion/model_factory.py、diffusion/eval_official.py、diffusion/oracle.py、docs/results/RESULT_LEDGER.md、docs/INFRA.md）。',
            { spaceAfter: 160 }
          ),

          // Appendix A
          h1('附录 A：小组成员工作分工'),
          makeTable(
            ['成员姓名', '具体工作内容与贡献说明'],
            [
              ['肖阳', '整体技术路线设计与解析推导；主干与全部对比模型实现、零拷贝 memmap 管线构建、Stride-1 残差 U-Net 与零初始化原型开发、Haar 监督 / 4 向平移 / Muon / WD-DCP 实现、7 大官方基线重训评测、三墙误差与频谱几何诊断脚本编写及汇报制作。'],
              ['谢志得', '提供大规模模型训练及基线、消融、Mamba 对照矩阵所需的 RTX 4090 48 GB 核心算力资源与硬件评测环境支撑，并参与前期技术路线可行性论证。'],
              ['曲泽阳', '参与网络结构对比分析与训练超参数调优策略探讨，围绕模型收敛稳定性与高频边缘细节恢复协助优化方案表现。'],
              ['房天乐', '协助完成 RealSR 数据集划分校验与多组实验评测数据核对，并参与实验报告文字梳理与排版校对。'],
            ]
          ),

          // Appendix B
          h1('附录 B：阶段 A 原型收敛与局部视觉定性验证'),
          p(
            '下图展示本地完整留存日志的阶段 A 原型检查点（同容量标准 SwinIR vs 零初始化对齐原型）在真实训练曲线与测试集 144×144 局部放大区域上的定性对照，仅作机制佐证，不替代正文主交付模型的 100 对定量评价。'
          ),
          ...figure('fig7_train_loss_curves.png', '图 11：阶段 A 原型真实收敛曲线（零初始化头消除初期验证跌至 26.69 dB 的冷启动震荡）。', 595),
          ...figure('fig8_visual_comparison.png', '图 12：RealSR V3 ×2 典型测试场景整图与 144×144 局部放大对比（Canon_003 / Canon_019 / Nikon_003）。', 595),
        ],
      },
    ],
  });

  const outPath = path.join(ROOT, 'RealSR_实验报告.docx');
  const buf = await Packer.toBuffer(doc);
  fs.writeFileSync(outPath, buf);
  console.log('Generated DOCX:', outPath, buf.length, 'bytes');
}

// ============================================================================
// PART 3: SYNC DELIVERABLES & FIGURES TO public/ FOR WEB SHOWCASE
// ============================================================================
function syncPublicAssets() {
  const deliverables = [
    'RealSR_真实超分_论文汇报.pptx',
    'RealSR_实验报告.docx',
    'RealSR_实验报告.md',
    'RealSR_汇报讲稿.md',
  ];
  for (const name of deliverables) {
    fs.copyFileSync(path.join(ROOT, name), path.join(PUB_DL, name));
  }

  for (const f of fs.readdirSync(FIGS)) {
    if (f.endsWith('.png')) {
      fs.copyFileSync(path.join(FIGS, f), path.join(PUB_FIGS, f));
    }
  }
  console.log('Synced deliverables to public/downloads/ and figures to public/figs/.');
}

await buildPptx();
if (process.env.PPT_ONLY !== '1') {
  await buildDocx();
  syncPublicAssets();
}
