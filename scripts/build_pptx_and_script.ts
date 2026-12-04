import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import PptxGenJS from 'pptxgenjs';
import {
  OFFICIAL_LADDER,
  SLIDES,
  TEAM_MEMBERS,
  type SlideMeta,
} from '../src/data/slidesData';
import {
  buildPacingTimeline,
  computeMainDurationSec,
  formatClock,
} from '../src/lib/deck';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const PPT_CHARTS_DIR = path.join(ROOT, 'public', 'figs', 'ppt_charts');
const DOC_FIGS_DIR = path.join(ROOT, 'docs', 'figs');
const PUB_DL = path.join(ROOT, 'public', 'downloads');

fs.mkdirSync(PUB_DL, { recursive: true });

// Pure White High-Contrast Classroom Palette (Zero Dark Slides, Zero Serif)
const C = {
  white: 'FFFFFF',
  surface: 'F8FAFC',
  tintBlue: 'EFF6FF',
  tintTeal: 'F0FDFA',
  ink: '0F172A',
  body: '1E293B',
  muted: '475569',
  subtle: '64748B',
  line: 'CBD5E1',
  lineLight: 'E2E8F0',
  navy: '143A73',
  teal: '0D6E68',
  crimson: 'C42B22',
  amber: 'B45309',
};

const ACCENT_HEX: Record<SlideMeta['accent'], string> = {
  navy: C.navy,
  teal: C.teal,
  crimson: C.crimson,
  amber: C.amber,
};

// HarmonyOS Sans SC (鸿蒙黑体) — falls back cleanly to system 黑体 on classroom Windows/macOS, never 宋体
const FONT = 'HarmonyOS Sans SC';
const MONO = 'Consolas';

function pngSize(filePath: string) {
  const buf = fs.readFileSync(filePath);
  const w = buf.readUInt32BE(16);
  const h = buf.readUInt32BE(20);
  return { w, h, ratio: w / h };
}

function fitBox(imgPath: string, x: number, y: number, maxW: number, maxH: number) {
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

// ============================================================================
// 1. SYNC 5-MINUTE MARKDOWN SCRIPT (ROOT + public/downloads)
// ============================================================================
function buildScriptMarkdown() {
  const timeline = buildPacingTimeline(SLIDES);
  const totalSec = computeMainDurationSec(SLIDES);
  const mainSlides = SLIDES.filter((s) => !s.isAppendix);

  const lines: string[] = [
    '# RealSR V3 ×2 真实图像超分辨率重建 · 五分钟凝练汇报讲稿',
    '',
    `> **汇报结构**：${mainSlides.length} 页主讲（严格卡点 **${formatClock(totalSec)}**，约 20–25 秒/页）+ ${SLIDES.length - mainSlides.length} 页 Q&A 备查附录`,
    '> **汇报团队**：肖阳 · 谢志得 · 曲泽阳 · 房天乐',
    '> **数据真相源**：`docs/results/RESULT_LEDGER.md` · `docs/INFRA.md` · `commit fa57004`',
    '',
    '---',
    '',
    '## 一、五分钟主讲时间轴总览',
    '',
    '| 页码 | 节拍 | 时长 | 核心板块 | 讲台金句 |',
    '| :---: | :---: | :---: | :--- | :--- |',
  ];

  SLIDES.forEach((s, i) => {
    if (s.isAppendix) return;
    const t = timeline[i];
    lines.push(
      `| P${s.code} | ${formatClock(t.startSec)}–${formatClock(t.endSec)} | ${s.durationSec}s | ${s.section} | 「${s.quote}」 |`
    );
  });

  lines.push('', '---', '', '## 二、逐页口播讲稿（13 页主报告）', '');

  SLIDES.forEach((s, i) => {
    if (s.isAppendix) return;
    const t = timeline[i];
    lines.push(`### P${s.code} · ${s.title}（${formatClock(t.startSec)}–${formatClock(t.endSec)}，${s.durationSec}s）`);
    lines.push('');
    lines.push(`> **金句**：「${s.quote}」`);
    lines.push('');
    lines.push(s.script);
    lines.push('');
  });

  lines.push('---', '', '## 三、Q&A 备查附录（按需应答，不计入 05:00）', '');

  SLIDES.filter((s) => s.isAppendix).forEach((s) => {
    lines.push(`### 附录 ${s.code} · ${s.title}`);
    lines.push('');
    lines.push(`> **金句**：「${s.quote}」`);
    lines.push('');
    lines.push(s.script);
    lines.push('');
  });

  const md = lines.join('\n');
  fs.writeFileSync(path.join(ROOT, 'RealSR_汇报讲稿.md'), md, 'utf-8');
  fs.writeFileSync(path.join(PUB_DL, 'RealSR_汇报讲稿.md'), md, 'utf-8');
  console.log('✓ Synced RealSR_汇报讲稿.md (root + public/downloads)');
}

// ============================================================================
// 2. BUILD 16-SLIDE (13 MAIN + 3 Q&A) PURE WHITE HARMONYOS SANS PPTX
// ============================================================================
async function buildPptx() {
  const pptx = new PptxGenJS();
  pptx.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in (16:9)
  pptx.author = '肖阳、谢志得、曲泽阳、房天乐';
  pptx.title = '真实超分的三大物理本性：WaveSR 架构设计与 RTX 4090 算效实证';
  pptx.subject = 'RealSR V3 ×2 真实图像超分辨率重建 · 5 分钟论文汇报';

  const timeline = buildPacingTimeline(SLIDES);
  const mainCount = SLIDES.filter((s) => !s.isAppendix).length;

  function addStandardHeader(
    slide: PptxGenJS.Slide,
    meta: SlideMeta,
    clockLabel: string,
    pageLabel: string
  ) {
    const accent = ACCENT_HEX[meta.accent];
    slide.background = { color: C.white };

    // Crisp 4pt top accent hairline
    slide.addShape(pptx.ShapeType.rect, {
      x: 0,
      y: 0,
      w: 13.333,
      h: 0.055,
      fill: { color: accent },
      line: { type: 'none' },
    });

    // Top metadata line (zero pills)
    slide.addText(
      [
        { text: meta.section, options: { bold: true, color: accent } },
        { text: '  ·  ', options: { color: C.line } },
        { text: meta.subtitle, options: { color: C.muted } },
      ],
      {
        x: 0.55,
        y: 0.16,
        w: 9.6,
        h: 0.28,
        fontFace: FONT,
        fontSize: 10.5,
        margin: 0,
        valign: 'middle',
      }
    );

    slide.addText(`${clockLabel}  |  ${pageLabel}`, {
      x: 10.2,
      y: 0.16,
      w: 2.58,
      h: 0.28,
      fontFace: MONO,
      fontSize: 10,
      bold: true,
      color: C.muted,
      align: 'right',
      margin: 0,
      valign: 'middle',
    });

    // Divider hairline
    slide.addShape(pptx.ShapeType.line, {
      x: 0.55,
      y: 0.48,
      w: 12.233,
      h: 0,
      line: { color: C.lineLight, width: 0.75 },
    });

    // Main title (bold HarmonyOS Sans)
    slide.addText(meta.title, {
      x: 0.55,
      y: 0.54,
      w: 12.233,
      h: 0.44,
      fontFace: FONT,
      fontSize: 20.5,
      bold: true,
      color: C.ink,
      margin: 0,
      valign: 'middle',
    });

    // Punchline quote directly beneath title
    slide.addText(`「${meta.quote}」`, {
      x: 0.55,
      y: 0.99,
      w: 12.233,
      h: 0.3,
      fontFace: FONT,
      fontSize: 12.5,
      bold: true,
      color: accent,
      margin: 0,
      valign: 'middle',
    });
  }

  function addTakeawayFooter(slide: PptxGenJS.Slide, meta: SlideMeta) {
    const accent = ACCENT_HEX[meta.accent];
    // Hairline above footer
    slide.addShape(pptx.ShapeType.line, {
      x: 0.55,
      y: 6.18,
      w: 12.233,
      h: 0,
      line: { color: C.lineLight, width: 0.9 },
    });

    const n = meta.keyTakeaways.length;
    const colW = 12.233 / n;
    meta.keyTakeaways.forEach((pt, i) => {
      const x = 0.55 + i * colW;
      if (i > 0) {
        slide.addShape(pptx.ShapeType.line, {
          x: x - 0.1,
          y: 6.3,
          w: 0,
          h: 0.88,
          line: { color: C.lineLight, width: 0.75 },
        });
      }
      slide.addText(`0${i + 1}`, {
        x: x + (i > 0 ? 0.08 : 0),
        y: 6.28,
        w: 0.36,
        h: 0.28,
        fontFace: MONO,
        fontSize: 10.5,
        bold: true,
        color: accent,
        margin: 0,
      });
      slide.addText(pt, {
        x: x + (i > 0 ? 0.44 : 0.36),
        y: 6.27,
        w: colW - (i > 0 ? 0.58 : 0.52),
        h: 0.98,
        fontFace: FONT,
        fontSize: 10.5,
        color: C.body,
        lineSpacingMultiple: 1.28,
        margin: 0,
        valign: 'top',
      });
    });
  }

  for (let idx = 0; idx < SLIDES.length; idx++) {
    const meta = SLIDES[idx];
    const t = timeline[idx];
    const clockLabel = !meta.isAppendix
      ? `${formatClock(t.startSec)}–${formatClock(t.endSec)} · ${meta.durationSec}s`
      : 'Q&A 备查';
    const pageLabel = meta.isAppendix
      ? `附录 ${meta.code}`
      : `${meta.code} / ${String(mainCount).padStart(2, '0')}`;

    const s = pptx.addSlide();
    s.addNotes(meta.script);

    // ------------------------------------------------------------------
    // P01 · PURE WHITE COVER SLIDE
    // ------------------------------------------------------------------
    if (meta.id === 'cover') {
      s.background = { color: C.white };
      s.addShape(pptx.ShapeType.rect, {
        x: 0,
        y: 0,
        w: 13.333,
        h: 0.07,
        fill: { color: C.navy },
        line: { type: 'none' },
      });

      // Top metadata bar
      s.addText('RealSR V3 ×2 · 真实图像超分辨率重建 · 5 分钟论文汇报', {
        x: 0.65,
        y: 0.28,
        w: 8.5,
        h: 0.3,
        fontFace: FONT,
        fontSize: 11.5,
        bold: true,
        color: C.navy,
        margin: 0,
      });
      s.addText(`${clockLabel}  ·  ${pageLabel}`, {
        x: 9.5,
        y: 0.28,
        w: 3.18,
        h: 0.3,
        fontFace: MONO,
        fontSize: 11,
        bold: true,
        color: C.muted,
        align: 'right',
        margin: 0,
      });
      s.addShape(pptx.ShapeType.line, {
        x: 0.65,
        y: 0.66,
        w: 12.033,
        h: 0,
        line: { color: C.lineLight, width: 0.9 },
      });

      // Left column (8/12)
      s.addText('问题诊断 · 架构推导 · 硬件算效 · 路线止损', {
        x: 0.65,
        y: 1.05,
        w: 7.8,
        h: 0.3,
        fontFace: FONT,
        fontSize: 12,
        bold: true,
        color: C.teal,
        margin: 0,
      });
      s.addText(meta.title, {
        x: 0.65,
        y: 1.42,
        w: 7.9,
        h: 1.45,
        fontFace: FONT,
        fontSize: 28,
        bold: true,
        color: C.ink,
        lineSpacingMultiple: 1.24,
        margin: 0,
      });

      // Punchline highlight band
      s.addShape(pptx.ShapeType.rect, {
        x: 0.65,
        y: 3.08,
        w: 7.85,
        h: 0.72,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.75 },
      });
      s.addText(`「${meta.quote}」`, {
        x: 0.85,
        y: 3.16,
        w: 7.45,
        h: 0.56,
        fontFace: FONT,
        fontSize: 16.5,
        bold: true,
        color: C.navy,
        valign: 'middle',
        margin: 0,
      });

      s.addText(meta.subtitle, {
        x: 0.65,
        y: 4.02,
        w: 7.85,
        h: 0.42,
        fontFace: FONT,
        fontSize: 13,
        color: C.body,
        margin: 0,
      });

      // 3 concrete findings strip
      s.addShape(pptx.ShapeType.line, {
        x: 0.65,
        y: 4.62,
        w: 7.85,
        h: 0,
        line: { color: C.lineLight, width: 0.75 },
      });
      const findings = [
        { num: '01', tag: '高频真缺口', color: C.crimson, desc: '1/4–1/2 最高倍频程功率比 0.436，a* = 0.86' },
        { num: '02', tag: '亚像素斑块错位', color: C.navy, desc: '噪底 49 dB 非墙，0.3–0.4 px 错位定参考带' },
        { num: '03', tag: '局部二维重建', color: C.teal, desc: 'Attention is not all you need · Mamba Out!' },
      ];
      findings.forEach((f, fi) => {
        const fx = 0.65 + fi * 2.68;
        s.addText(`${f.num}  ${f.tag}`, {
          x: fx,
          y: 4.82,
          w: 2.5,
          h: 0.3,
          fontFace: FONT,
          fontSize: 12.5,
          bold: true,
          color: f.color,
          margin: 0,
        });
        s.addText(f.desc, {
          x: fx,
          y: 5.16,
          w: 2.5,
          h: 0.85,
          fontFace: FONT,
          fontSize: 11,
          color: C.body,
          lineSpacingMultiple: 1.32,
          margin: 0,
        });
      });

      // Right vertical divider + 4 KPI rail
      s.addShape(pptx.ShapeType.line, {
        x: 8.85,
        y: 1.0,
        w: 0,
        h: 5.45,
        line: { color: C.line, width: 1.0 },
      });
      const kpis = [
        { val: '34.46 dB', label: 'WaveSR 主交付 PSNR-Y', sub: '+0.44 vs SwinIR · +2.73 vs Bicubic', col: C.navy },
        { val: '34.7% MFU', label: '高 MFU 就是高效率（> DiT 30.8%）', sub: '交付 b64 算量 1/11 · 吞吐快 7.4×', col: C.teal },
        { val: '87 / 100', label: '逐图压倒 SwinIR-classical', sub: '无投影版 · Wilcoxon p = 1.31×10⁻¹⁴', col: C.navy },
        { val: '1.6 h', label: '单卡 4090 同预算重训工时', sub: '快 SRFormer/HAT 约 25× · 加载 3.1×', col: C.teal },
      ];
      kpis.forEach((k, ki) => {
        const ky = 1.04 + ki * 1.38;
        if (ki > 0) {
          s.addShape(pptx.ShapeType.line, {
            x: 9.18,
            y: ky - 0.14,
            w: 3.5,
            h: 0,
            line: { color: C.lineLight, width: 0.75 },
          });
        }
        s.addText(k.val, {
          x: 9.18,
          y: ky,
          w: 3.5,
          h: 0.44,
          fontFace: MONO,
          fontSize: 23,
          bold: true,
          color: k.col,
          margin: 0,
        });
        s.addText(k.label, {
          x: 9.18,
          y: ky + 0.46,
          w: 3.5,
          h: 0.28,
          fontFace: FONT,
          fontSize: 11.5,
          bold: true,
          color: C.ink,
          margin: 0,
        });
        s.addText(k.sub, {
          x: 9.18,
          y: ky + 0.76,
          w: 3.5,
          h: 0.34,
          fontFace: MONO,
          fontSize: 9.8,
          color: C.muted,
          margin: 0,
        });
      });

      // Bottom attribution bar
      s.addShape(pptx.ShapeType.line, {
        x: 0.65,
        y: 6.72,
        w: 12.033,
        h: 0,
        line: { color: C.lineLight, width: 0.9 },
      });
      s.addText('汇报团队：肖阳 · 谢志得 · 曲泽阳 · 房天乐', {
        x: 0.65,
        y: 6.84,
        w: 6.0,
        h: 0.32,
        fontFace: FONT,
        fontSize: 11.5,
        bold: true,
        color: C.ink,
        margin: 0,
      });
      s.addText('RTX 4090 48 GB · RealSR V3 (390 / 16 / 100) · Commit fa57004', {
        x: 6.8,
        y: 6.84,
        w: 5.88,
        h: 0.32,
        fontFace: MONO,
        fontSize: 10.5,
        color: C.muted,
        align: 'right',
        margin: 0,
      });
      continue;
    }

    // ------------------------------------------------------------------
    // P13 · PURE WHITE CONCLUSION MANIFESTO
    // ------------------------------------------------------------------
    if (meta.id === 'conclusion') {
      s.background = { color: C.white };
      s.addShape(pptx.ShapeType.rect, {
        x: 0,
        y: 0,
        w: 13.333,
        h: 0.07,
        fill: { color: C.navy },
        line: { type: 'none' },
      });
      s.addText(meta.section, {
        x: 0.65,
        y: 0.28,
        w: 8.0,
        h: 0.3,
        fontFace: FONT,
        fontSize: 11.5,
        bold: true,
        color: C.navy,
        margin: 0,
      });
      s.addText(`${clockLabel}  ·  ${pageLabel}`, {
        x: 9.5,
        y: 0.28,
        w: 3.18,
        h: 0.3,
        fontFace: MONO,
        fontSize: 11,
        bold: true,
        color: C.muted,
        align: 'right',
        margin: 0,
      });
      s.addShape(pptx.ShapeType.line, {
        x: 0.65,
        y: 0.66,
        w: 12.033,
        h: 0,
        line: { color: C.lineLight, width: 0.9 },
      });

      s.addText(meta.title, {
        x: 0.65,
        y: 1.05,
        w: 12.033,
        h: 0.65,
        fontFace: FONT,
        fontSize: 27,
        bold: true,
        color: C.ink,
        margin: 0,
      });

      s.addShape(pptx.ShapeType.rect, {
        x: 0.65,
        y: 1.88,
        w: 12.033,
        h: 0.66,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.75 },
      });
      s.addText(`「${meta.quote}」`, {
        x: 0.85,
        y: 1.94,
        w: 11.633,
        h: 0.54,
        fontFace: FONT,
        fontSize: 17,
        bold: true,
        color: C.navy,
        valign: 'middle',
        margin: 0,
      });

      const pillars = [
        {
          num: '01',
          tag: '空间与算效',
          col: C.navy,
          motto: 'Attention is not all you need · 高 MFU 就是高效率',
          body: '超分靠局部卷积而非全图全局注意力。128 对齐 U-Net MFU 34.7% 反超 DiT 30.8%，交付 b64 单图算量仅 1/11、吞吐快 7.4×；Stride-1 保相位（+0.55 dB）胜过四倍扩参（+0.05 dB）。',
        },
        {
          num: '02',
          tag: '频域双向闭环',
          col: C.teal,
          motto: '空间交给 U-Net，频域交给 Haar',
          body: '分频留在损失端绝不拆碎骨干（34.31 vs 双路 33.85）；训练补 2 级高频（剔除 LL）+ Muon（+0.15 dB），推理 WD-DCP 高频改写严格 0.000000 仅纠低频，登顶 34.46 dB。',
        },
        {
          num: '03',
          tag: '负面止损与边界',
          col: C.crimson,
          motto: 'Mamba Out!《三体Ⅱ》蚂蚁爬墓碑',
          body: '1D 光栅割裂二维邻域且难走 Tensor Core（MFU ≥3.6%），4.7× 样本仍输 0.59M VDSR；流匹配与 GAN 均低于 Bicubic 地板。3.1× 零拷贝缓存与门禁支撑 156 份实验全部可复现。',
        },
      ];

      pillars.forEach((p, pi) => {
        const px = 0.65 + pi * 4.12;
        if (pi > 0) {
          s.addShape(pptx.ShapeType.line, {
            x: px - 0.16,
            y: 2.94,
            w: 0,
            h: 3.25,
            line: { color: C.lineLight, width: 0.9 },
          });
        }
        s.addText(`${p.num}  ${p.tag}`, {
          x: px,
          y: 2.94,
          w: 3.8,
          h: 0.3,
          fontFace: FONT,
          fontSize: 11.5,
          bold: true,
          color: C.subtle,
          margin: 0,
        });
        s.addText(p.motto, {
          x: px,
          y: 3.3,
          w: 3.8,
          h: 0.66,
          fontFace: FONT,
          fontSize: 15,
          bold: true,
          color: p.col,
          lineSpacingMultiple: 1.24,
          margin: 0,
        });
        s.addText(p.body, {
          x: px,
          y: 4.06,
          w: 3.8,
          h: 2.2,
          fontFace: FONT,
          fontSize: 12,
          color: C.body,
          lineSpacingMultiple: 1.42,
          margin: 0,
        });
      });

      s.addShape(pptx.ShapeType.line, {
        x: 0.65,
        y: 6.72,
        w: 12.033,
        h: 0,
        line: { color: C.lineLight, width: 0.9 },
      });
      s.addText('谢谢各位老师、同学聆听 · 欢迎批评指正', {
        x: 0.65,
        y: 6.84,
        w: 6.2,
        h: 0.32,
        fontFace: FONT,
        fontSize: 12,
        bold: true,
        color: C.ink,
        margin: 0,
      });
      s.addText('Q&A 备查附录：A1 Infra 底座 · A2 实拍与收敛 · A3 全量台账', {
        x: 6.8,
        y: 6.84,
        w: 5.88,
        h: 0.32,
        fontFace: MONO,
        fontSize: 10.5,
        bold: true,
        color: C.navy,
        align: 'right',
        margin: 0,
      });
      continue;
    }

    // ------------------------------------------------------------------
    // APPENDIX A1 · SINGLE-GPU INFRA & REPRODUCIBILITY
    // ------------------------------------------------------------------
    if (meta.id === 'appendix_infra') {
      addStandardHeader(s, meta, clockLabel, pageLabel);

      const infraTable: PptxGenJS.TableRow[] = [
        [
          { text: '工程模块', options: { bold: true, color: C.white, fill: { color: C.navy } } },
          { text: '配置 / 约束', options: { bold: true, color: C.white, fill: { color: C.navy } } },
          { text: '实测收益', options: { bold: true, color: C.white, fill: { color: C.navy } } },
          { text: '拦截缺陷 / 机制', options: { bold: true, color: C.white, fill: { color: C.navy } } },
        ],
        [
          { text: '零拷贝数据管线', options: { bold: true, color: C.ink } },
          { text: '31.23 GB memmap\n4,562 张 / 21 s', options: { fontFace: MONO, fontSize: 9.5 } },
          { text: '84 → 258 samples/s\n(提速 3.1×)', options: { fontFace: MONO, bold: true, color: C.teal, fontSize: 9.5 } },
          { text: 'torch.set_num_threads(1) 根除 288 线程 OMP 抢核与解码抖动' },
        ],
        [
          { text: '显存拐点选批', options: { bold: true, color: C.ink } },
          { text: 'RTX 4090 48 GB\n≤ 40 GB 预算', options: { fontFace: MONO, fontSize: 9.5 } },
          { text: 'U-Net 233 img/s\n34.7% MFU', options: { fontFace: MONO, bold: true, color: C.teal, fontSize: 9.5 } },
          { text: '实测峰值显存与张量核心 128 对齐宽度自动匹配批大小' },
        ],
        [
          { text: 'tiling_gate 门禁', options: { bold: true, color: C.ink } },
          { text: '合成图块边界\n45–59 dB 校验', options: { fontFace: MONO, fontSize: 9.5 } },
          { text: '0 报错跑完\n8/8 重训基线', options: { fontFace: MONO, bold: true, color: C.teal, fontSize: 9.5 } },
          { text: '拦下 HAT win16 边缘 72 崩溃、变量遮蔽及 3 处 −9 dB 硬编码残差' },
        ],
        [
          { text: '审计与幂等编排', options: { bold: true, color: C.ink } },
          { text: 'tmux + setsid\nwait_gpu (<2 GB)', options: { fontFace: MONO, fontSize: 9.5 } },
          { text: '156 份 A-strict\n全量可复现', options: { fontFace: MONO, bold: true, color: C.teal, fontSize: 9.5 } },
          { text: 'eval.json 幂等 SKIP；全量回审 args.json 堵住默认 --batch 8 坑' },
        ],
      ];

      s.addTable(infraTable, {
        x: 0.55,
        y: 1.44,
        w: 7.45,
        h: 4.5,
        fontFace: FONT,
        fontSize: 10.2,
        color: C.body,
        border: { pt: 0.6, color: C.line },
        valign: 'middle',
        colW: [1.55, 1.85, 1.65, 2.4],
      });

      // Right light classroom code box
      s.addShape(pptx.ShapeType.rect, {
        x: 8.22,
        y: 1.44,
        w: 4.56,
        h: 4.5,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.9 },
      });
      s.addText('单一真相源 · 可复现指令  (commit fa57004)', {
        x: 8.4,
        y: 1.56,
        w: 4.2,
        h: 0.3,
        fontFace: FONT,
        fontSize: 11,
        bold: true,
        color: C.navy,
        margin: 0,
      });
      s.addShape(pptx.ShapeType.line, {
        x: 8.4,
        y: 1.92,
        w: 4.2,
        h: 0,
        line: { color: C.line, width: 0.75 },
      });
      s.addText(
        [
          '# 1. 免训练三墙物理诊断',
          'python diffusion/oracle.py --scale 2',
          '',
          '# 2. 构建 31.23 GB 零拷贝 memmap (21 s)',
          'python exp/build_memmap.py --split train',
          '',
          '# 3. 烧卡前全模型 tiling_gate 边界门禁',
          'python exp/tiling_gate.py --all-models',
          '',
          '# 4. WaveSR 18.7M 主交付评测 (+WD-DCP+TTA)',
          'python diffusion/eval_official.py \\',
          '  --ckpt ckpts/wavesr_b64_haar8_muon.pt \\',
          '  --wddcp-eta 0.12 --tta 8',
        ].join('\n'),
        {
          x: 8.4,
          y: 2.04,
          w: 4.2,
          h: 3.3,
          fontFace: MONO,
          fontSize: 9.5,
          color: C.ink,
          lineSpacingMultiple: 1.32,
          margin: 0,
        }
      );
      s.addText('全量原始记录固化于 docs/results/RESULT_LEDGER.md 与 docs/INFRA.md', {
        x: 8.4,
        y: 5.48,
        w: 4.2,
        h: 0.38,
        fontFace: FONT,
        fontSize: 9.5,
        bold: true,
        color: C.muted,
        margin: 0,
      });

      addTakeawayFooter(s, meta);
      continue;
    }

    // ------------------------------------------------------------------
    // APPENDIX A2 · REAL PHOTOGRAPHIC & LOG VISUAL EVIDENCE
    // ------------------------------------------------------------------
    if (meta.id === 'appendix_visual') {
      addStandardHeader(s, meta, clockLabel, pageLabel);

      const fig7 = path.join(DOC_FIGS_DIR, 'fig7_train_loss_curves.png');
      const fig8 = path.join(DOC_FIGS_DIR, 'fig8_visual_comparison.png');

      // Left frame
      s.addShape(pptx.ShapeType.rect, {
        x: 0.55,
        y: 1.44,
        w: 5.1,
        h: 4.54,
        fill: { color: C.white },
        line: { color: C.line, width: 0.8 },
      });
      if (fs.existsSync(fig7)) {
        const b7 = fitBox(fig7, 0.65, 1.54, 4.9, 3.72);
        s.addImage({ path: fig7, x: b7.x, y: b7.y, w: b7.w, h: b7.h });
      }
      s.addText('图 A-1 · 真实训练收敛日志：无零初始化初期崩至 26.69 dB；零初始化稳站 31.73 dB 平滑升至 32.78 dB。', {
        x: 0.68,
        y: 5.34,
        w: 4.84,
        h: 0.58,
        fontFace: FONT,
        fontSize: 9.5,
        color: C.body,
        margin: 0,
      });

      // Right frame
      s.addShape(pptx.ShapeType.rect, {
        x: 5.85,
        y: 1.44,
        w: 6.933,
        h: 4.54,
        fill: { color: C.white },
        line: { color: C.line, width: 0.8 },
      });
      if (fs.existsSync(fig8)) {
        const b8 = fitBox(fig8, 5.95, 1.54, 6.733, 3.72);
        s.addImage({ path: fig8, x: b8.x, y: b8.y, w: b8.w, h: b8.h });
      }
      s.addText('图 A-2 · 典型实拍 144×144 局部特写：菜单文字 +2.40 dB、松针 +2.24 dB、铁栅栏 +1.61 dB，显著抑锯齿振铃。', {
        x: 5.98,
        y: 5.34,
        w: 6.67,
        h: 0.58,
        fontFace: FONT,
        fontSize: 9.5,
        color: C.body,
        margin: 0,
      });

      addTakeawayFooter(s, meta);
      continue;
    }

    // ------------------------------------------------------------------
    // APPENDIX A3 · FULL 12-MODEL LEDGER & TEAM ATTRIBUTION
    // ------------------------------------------------------------------
    if (meta.id === 'appendix_ledger') {
      addStandardHeader(s, meta, clockLabel, pageLabel);

      const ledgerRows: PptxGenJS.TableRow[] = [
        [
          { text: '模型（A-strict 100 对全图）', options: { bold: true, color: C.white, fill: { color: C.navy } } },
          { text: '参数', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: '预训练', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: '样本', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: '工时', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: 'PSNR(raw)', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: 'PSNR(+TTA)', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: 'SSIM-Y', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: 'MUSIQ', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
          { text: 'MANIQA', options: { bold: true, color: C.white, fill: { color: C.navy }, align: 'right' } },
        ],
        ...OFFICIAL_LADDER.map((r) => {
          const isMain = r.name.includes('主交付');
          const isUnet = r.tier === 'unet';
          const bg = isMain ? C.tintBlue : isUnet ? C.tintTeal : C.white;
          const bold = isMain || isUnet;
          return [
            { text: `${r.name}  (${r.tag})`, options: { fill: { color: bg }, bold, color: isMain ? C.navy : isUnet ? C.teal : C.ink } },
            { text: r.params, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.pretrain, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.realSamples, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.hours, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.psnrRaw.toFixed(2), options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            {
              text: r.psnrTta !== null ? r.psnrTta.toFixed(2) : '—',
              options: { fill: { color: bg }, align: 'right', fontFace: MONO, bold, color: isMain ? C.navy : C.ink },
            },
            { text: r.ssimY.toFixed(4), options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.musiq.toFixed(2), options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.maniqa.toFixed(4), options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
          ];
        }),
      ];

      s.addTable(ledgerRows, {
        x: 0.55,
        y: 1.4,
        w: 12.233,
        h: 4.3,
        fontFace: FONT,
        fontSize: 9.2,
        color: C.body,
        border: { pt: 0.5, color: C.lineLight },
        valign: 'middle',
        colW: [3.2, 0.85, 0.78, 0.82, 0.72, 1.08, 1.15, 1.15, 1.24, 1.243],
      });

      s.addText(
        '* WaveSR 含 3.2M BSRGAN 退化预训练（4.5h）+ 1.28M 真实微调（1.6h，共 6.1h）；† 早停点实测；‡ 41.2M 跨预算参考；GT MANIQA = 0.3273。',
        {
          x: 0.55,
          y: 5.76,
          w: 12.233,
          h: 0.28,
          fontFace: FONT,
          fontSize: 8.8,
          color: C.muted,
          margin: 0,
        }
      );

      // Team 4-col strip
      s.addShape(pptx.ShapeType.line, {
        x: 0.55,
        y: 6.12,
        w: 12.233,
        h: 0,
        line: { color: C.line, width: 0.75 },
      });
      TEAM_MEMBERS.forEach((m, mi) => {
        const mx = 0.55 + mi * 3.08;
        s.addText(`${m.name} · ${m.role}`, {
          x: mx,
          y: 6.22,
          w: 2.95,
          h: 0.26,
          fontFace: FONT,
          fontSize: 10.5,
          bold: true,
          color: C.navy,
          margin: 0,
        });
        s.addText(m.detail, {
          x: mx,
          y: 6.5,
          w: 2.95,
          h: 0.75,
          fontFace: FONT,
          fontSize: 9.0,
          color: C.muted,
          lineSpacingMultiple: 1.22,
          margin: 0,
        });
      });
      continue;
    }

    // ------------------------------------------------------------------
    // P02–P12 · PURE WHITE CONTENT SLIDES WITH CRISP 1680x630 PNG CHART
    // ------------------------------------------------------------------
    addStandardHeader(s, meta, clockLabel, pageLabel);

    if (meta.chartId) {
      const chartPng = path.join(PPT_CHARTS_DIR, `${meta.chartId}.png`);
      if (!fs.existsSync(chartPng)) {
        throw new Error(`Missing chart PNG plate: ${chartPng}`);
      }
      // Subtle crisp border frame around chart plate
      s.addShape(pptx.ShapeType.rect, {
        x: 0.55,
        y: 1.38,
        w: 12.233,
        h: 4.66,
        fill: { color: C.white },
        line: { color: C.lineLight, width: 0.8 },
      });
      const box = fitBox(chartPng, 0.62, 1.44, 12.093, 4.54);
      s.addImage({ path: chartPng, x: box.x, y: box.y, w: box.w, h: box.h });
    }

    addTakeawayFooter(s, meta);
  }

  const outRoot = path.join(ROOT, 'RealSR_真实超分_论文汇报.pptx');
  const outPub = path.join(PUB_DL, 'RealSR_真实超分_论文汇报.pptx');
  await pptx.writeFile({ fileName: outRoot });
  fs.copyFileSync(outRoot, outPub);
  console.log(`✓ Built 16-slide (13 main + 3 Q&A) pure-white HarmonyOS Sans PPTX -> ${outRoot} & ${outPub}`);
}

async function main() {
  buildScriptMarkdown();
  await buildPptx();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
