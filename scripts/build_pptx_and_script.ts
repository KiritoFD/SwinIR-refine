import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import PptxGenJS from 'pptxgenjs';
import {
  FOUR_PILLARS,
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
const DOC_FIGS_DIR = path.join(ROOT, 'public', 'figs');
const PUB_DL = path.join(ROOT, 'public', 'downloads');

fs.mkdirSync(PUB_DL, { recursive: true });

// Pure White High-Contrast Classroom Palette (Zero Dark Slides, Zero Serif)
const C = {
  white: 'FFFFFF',
  surface: 'F8FAFC',
  tintBlue: 'EFF6FF',
  tintTeal: 'F0FDFA',
  tintAmber: 'FFFBEB',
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
    '# WaveSR：回归二维物理逆问题 · 五分钟凝练汇报讲稿',
    '',
    `> **汇报结构**：${mainSlides.length} 页主讲（严格卡点 **${formatClock(totalSec)}**，四大科学支柱层层推进）+ ${SLIDES.length - mainSlides.length} 页 Q&A 备查附录`,
    '> **总论点**：真实超分是二维物理逆问题。在有限数据与算力下，匹配任务的归纳偏置，比盲目扩大模型和引入复杂算子更有效。',
    '> **汇报团队**：肖阳 · 谢志得 · 曲泽阳 · 房天乐',
    '> **数据真相源**：`docs/results/RESULT_LEDGER.md` · `docs/INFRA.md` · `commit fa57004`',
    '',
    '---',
    '',
    '## 一、五分钟主讲时间轴总览（10 页主讲）',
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

  lines.push('', '---', '', `## 二、逐页口播讲稿（${mainSlides.length} 页主报告）`, '');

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
// 2. BUILD 14-SLIDE (10 MAIN + 4 Q&A) PURE WHITE HARMONYOS SANS PPTX
// ============================================================================
async function buildPptx() {
  const pptx = new PptxGenJS();
  pptx.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in (16:9)
  pptx.author = '肖阳、谢志得、曲泽阳、房天乐';
  pptx.title = 'WaveSR：回归二维物理逆问题';
  pptx.subject = 'RealSR V3 ×2 真实图像超分辨率的空间—频域归纳偏置设计';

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

    slide.addShape(pptx.ShapeType.rect, {
      x: 0,
      y: 0,
      w: 13.333,
      h: 0.055,
      fill: { color: accent },
      line: { type: 'none' },
    });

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

    slide.addShape(pptx.ShapeType.line, {
      x: 0.55,
      y: 0.48,
      w: 12.233,
      h: 0,
      line: { color: C.lineLight, width: 0.75 },
    });

    slide.addText(meta.title, {
      x: 0.55,
      y: 0.54,
      w: 12.233,
      h: 0.44,
      fontFace: FONT,
      fontSize: 21,
      bold: true,
      color: C.ink,
      margin: 0,
      valign: 'middle',
    });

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
        fontSize: 10.2,
        color: C.body,
        lineSpacingMultiple: 1.26,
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
    // P01 · COVER (WaveSR：回归二维物理逆问题 + 四大支柱)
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

      s.addText('RealSR V3 ×2 · 空间—频域归纳偏置研究 · 5 分钟论文汇报', {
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

      s.addText('物理问题诊断 → 归纳偏置推导 → 架构设计 → 受控实验 → 硬件实证', {
        x: 0.65,
        y: 1.0,
        w: 7.9,
        h: 0.3,
        fontFace: FONT,
        fontSize: 11.5,
        bold: true,
        color: C.teal,
        margin: 0,
      });
      s.addText(meta.title, {
        x: 0.65,
        y: 1.38,
        w: 7.9,
        h: 0.88,
        fontFace: FONT,
        fontSize: 33,
        bold: true,
        color: C.ink,
        margin: 0,
      });

      s.addShape(pptx.ShapeType.rect, {
        x: 0.65,
        y: 2.38,
        w: 7.85,
        h: 0.84,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.75 },
      });
      s.addText(`总论点：真实超分是二维物理逆问题。${meta.quote}`, {
        x: 0.85,
        y: 2.46,
        w: 7.45,
        h: 0.68,
        fontFace: FONT,
        fontSize: 14.5,
        bold: true,
        color: C.navy,
        valign: 'middle',
        lineSpacingMultiple: 1.25,
        margin: 0,
      });

      // 2x2 Four Scientific Pillars grid
      FOUR_PILLARS.forEach((p, pi) => {
        const col = pi % 2;
        const row = Math.floor(pi / 2);
        const px = 0.65 + col * 4.02;
        const py = 3.52 + row * 1.48;
        const accentHex = ACCENT_HEX[p.accent];

        s.addShape(pptx.ShapeType.rect, {
          x: px,
          y: py,
          w: 0.05,
          h: 1.18,
          fill: { color: accentHex },
          line: { type: 'none' },
        });
        s.addText(`${p.num}  ${p.pillar}`, {
          x: px + 0.16,
          y: py,
          w: 3.65,
          h: 0.34,
          fontFace: FONT,
          fontSize: 12.5,
          bold: true,
          color: accentHex,
          margin: 0,
        });
        s.addText(p.conclusion, {
          x: px + 0.16,
          y: py + 0.38,
          w: 3.65,
          h: 0.8,
          fontFace: FONT,
          fontSize: 11,
          color: C.body,
          lineSpacingMultiple: 1.3,
          margin: 0,
        });
      });

      // Right vertical divider + 4 stratified KPI rail
      s.addShape(pptx.ShapeType.line, {
        x: 8.85,
        y: 1.0,
        w: 0,
        h: 5.45,
        line: { color: C.line, width: 1.0 },
      });
      const kpis = [
        { val: '34.41 dB', label: 'WaveSR 正式主结果（无投影+TTA）', sub: '87/100 逐图胜 SwinIR · p = 1.31×10⁻¹⁴', col: C.navy },
        { val: '34.46 dB', label: '低频一致扩展（+WD-DCP）', sub: '高频增量 0.000000 · η=0.12 平坦平台', col: C.teal },
        { val: '+0.55 dB', label: 'Stride-1 保相位（不增参数）', sub: '胜过四倍扩参 18.7M→72.5M (+0.05 dB)', col: C.navy },
        { val: '7.4×', label: 'WaveSR b64 相对 DiT 训练吞吐', sub: '233 vs 31.7 img/s · 5M U-Net 反超 34M DiT', col: C.teal },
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
          fontSize: 11.2,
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
          fontSize: 9.5,
          color: C.muted,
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
    // P09 · REAL VISUAL COMPARISON (fig8 + per-image win evidence)
    // ------------------------------------------------------------------
    if (meta.id === 'visual_comparison') {
      addStandardHeader(s, meta, clockLabel, pageLabel);

      const fig8 = path.join(DOC_FIGS_DIR, 'fig8_visual_comparison.png');
      s.addShape(pptx.ShapeType.rect, {
        x: 0.55,
        y: 1.4,
        w: 7.25,
        h: 4.62,
        fill: { color: C.white },
        line: { color: C.line, width: 0.8 },
      });
      if (fs.existsSync(fig8)) {
        const b8 = fitBox(fig8, 0.65, 1.5, 7.05, 3.85);
        s.addImage({ path: fig8, x: b8.x, y: b8.y, w: b8.w, h: b8.h });
      }
      s.addText(
        '图 9 · RealSR 144×144 实拍放大对比：在 Canon 菜单细字、树梢松针与 Nikon 金属栅栏三组高频边缘上，锯齿与过冲振铃显著收敛。',
        {
          x: 0.68,
          y: 5.42,
          w: 7.0,
          h: 0.54,
          fontFace: FONT,
          fontSize: 9.2,
          color: C.muted,
          margin: 0,
        }
      );

      // Right panel: scene gains + whole test-set win rate
      s.addShape(pptx.ShapeType.rect, {
        x: 8.0,
        y: 1.4,
        w: 4.783,
        h: 2.32,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.8 },
      });
      s.addText('三类典型高频边缘局部定量改善', {
        x: 8.18,
        y: 1.52,
        w: 4.4,
        h: 0.28,
        fontFace: FONT,
        fontSize: 11.5,
        bold: true,
        color: C.teal,
        margin: 0,
      });
      const scenes = [
        { k: 'Canon_003 · 菜单细字', v: '+2.40 dB RGB', d: '笔画断裂与阶梯锯齿明显收敛' },
        { k: 'Canon_019 · 树梢松针', v: '+2.24 dB RGB', d: '细密高频针叶轮廓清晰分离' },
        { k: 'Nikon_003 · 金属栅栏', v: '+1.61 dB RGB', d: '规则周期边缘振铃大幅抑制' },
      ];
      scenes.forEach((sc, si) => {
        const sy = 1.9 + si * 0.58;
        s.addText(sc.k, { x: 8.18, y: sy, w: 2.8, h: 0.24, fontFace: FONT, fontSize: 10.5, bold: true, color: C.ink, margin: 0 });
        s.addText(sc.v, { x: 10.95, y: sy, w: 1.65, h: 0.24, fontFace: MONO, fontSize: 10.5, bold: true, color: C.teal, align: 'right', margin: 0 });
        s.addText(sc.d, { x: 8.18, y: sy + 0.25, w: 4.4, h: 0.24, fontFace: FONT, fontSize: 9.6, color: C.muted, margin: 0 });
      });

      s.addShape(pptx.ShapeType.rect, {
        x: 8.0,
        y: 3.88,
        w: 4.783,
        h: 1.25,
        fill: { color: C.tintBlue },
        line: { color: '93C5FD', width: 0.9 },
      });
      s.addText('全测试集 100 对逐图稳健性实证（Canon + Nikon）', {
        x: 8.18,
        y: 3.98,
        w: 4.4,
        h: 0.26,
        fontFace: FONT,
        fontSize: 10.8,
        bold: true,
        color: C.navy,
        margin: 0,
      });
      s.addText('87 / 100', { x: 8.18, y: 4.3, w: 2.1, h: 0.4, fontFace: MONO, fontSize: 20, bold: true, color: C.navy, margin: 0 });
      s.addText('WaveSR 胜 SwinIR (p=1.31×10⁻¹⁴)', { x: 8.18, y: 4.74, w: 2.35, h: 0.28, fontFace: FONT, fontSize: 9.2, color: C.body, margin: 0 });
      s.addText('0.1135', { x: 10.65, y: 4.3, w: 1.95, h: 0.4, fontFace: MONO, fontSize: 20, bold: true, color: C.teal, margin: 0 });
      s.addText('全参考 DISTS 降 2.3%', { x: 10.65, y: 4.74, w: 1.95, h: 0.28, fontFace: FONT, fontSize: 9.2, color: C.body, margin: 0 });

      s.addShape(pptx.ShapeType.rect, {
        x: 8.0,
        y: 5.26,
        w: 4.783,
        h: 0.76,
        fill: { color: C.white },
        line: { color: C.lineLight, width: 0.8 },
      });
      s.addText(
        '感知指标审慎说明：GT 原图 MANIQA 仅 0.3273（低于多数模型输出），正文以保真 PSNR/SSIM 与全参考 DISTS 为核心判据。',
        { x: 8.16, y: 5.34, w: 4.46, h: 0.6, fontFace: FONT, fontSize: 9.5, color: C.muted, margin: 0, valign: 'middle' }
      );

      addTakeawayFooter(s, meta);
      continue;
    }

    // ------------------------------------------------------------------
    // P10 · CONCLUSION (四大技术发现)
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
        y: 0.94,
        w: 12.033,
        h: 0.58,
        fontFace: FONT,
        fontSize: 30,
        bold: true,
        color: C.ink,
        margin: 0,
      });

      s.addShape(pptx.ShapeType.rect, {
        x: 0.65,
        y: 1.66,
        w: 12.033,
        h: 0.62,
        fill: { color: C.surface },
        line: { color: C.line, width: 0.75 },
      });
      s.addText(`「${meta.quote}」`, {
        x: 0.85,
        y: 1.72,
        w: 11.633,
        h: 0.5,
        fontFace: FONT,
        fontSize: 16.5,
        bold: true,
        color: C.navy,
        valign: 'middle',
        margin: 0,
      });

      const discoveries = [
        {
          num: '01',
          title: '正确的感受野',
          pillar: 'Attention is not all you need',
          col: C.navy,
          body: 'Convolution for Precision, Attention for Context。浅层 3×3 卷积守空间精度，深层 L3/L4 放注意力令两两交互降 16–256×；5M U-Net (33.94) 反超 34M DiT-S (33.76)。',
        },
        {
          num: '02',
          title: '正确的空间归纳偏置',
          pillar: 'Inductive bias over brute-force scaling',
          col: C.navy,
          body: '全分辨率 Stride-1 入口配合零初始化残差，保相位一步获 +0.55 dB；而四倍扩参（18.7M→72.5M）仅增 +0.05 dB，有限数据下结构设计优先于盲目扩参。',
        },
        {
          num: '03',
          title: '正确的频域分工',
          pillar: 'Space to U-Net, Frequency to Haar',
          col: C.teal,
          body: '空间骨干统一重建、绝不拆网（34.31 vs 双路 33.85）；训练端 Haar 高频监督剔除 LL，推理端探索性 WD-DCP 冻结高频（0.000000）仅纠低频，正式主结果达 34.41 dB。',
        },
        {
          num: '04',
          title: '正确的二维计算结构',
          pillar: 'Mamba Out!',
          col: C.crimson,
          body: '一维光栅割裂二维邻域，Mamba 喂至 4.7× 样本（33.42）仍输 0.59M 经典卷积 VDSR（33.68）；1:2:4:4 多尺度卷积在任务与硬件上双重对齐，达 7.4× DiT 训练吞吐。',
        },
      ];

      discoveries.forEach((d, di) => {
        const col = di % 2;
        const row = Math.floor(di / 2);
        const dx = 0.65 + col * 6.18;
        const dy = 2.54 + row * 2.02;

        s.addShape(pptx.ShapeType.rect, {
          x: dx,
          y: dy,
          w: 5.85,
          h: 1.78,
          fill: { color: C.surface },
          line: { color: C.lineLight, width: 0.8 },
        });
        s.addShape(pptx.ShapeType.rect, {
          x: dx,
          y: dy,
          w: 0.08,
          h: 1.78,
          fill: { color: d.col },
          line: { type: 'none' },
        });
        s.addText(`${d.num}  ${d.title}`, {
          x: dx + 0.22,
          y: dy + 0.14,
          w: 2.6,
          h: 0.34,
          fontFace: FONT,
          fontSize: 14.5,
          bold: true,
          color: C.ink,
          margin: 0,
        });
        s.addText(d.pillar, {
          x: dx + 2.75,
          y: dy + 0.16,
          w: 2.95,
          h: 0.3,
          fontFace: MONO,
          fontSize: 10,
          bold: true,
          color: d.col,
          align: 'right',
          margin: 0,
        });
        s.addText(d.body, {
          x: dx + 0.22,
          y: dy + 0.56,
          w: 5.45,
          h: 1.12,
          fontFace: FONT,
          fontSize: 11.2,
          color: C.body,
          lineSpacingMultiple: 1.36,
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
      s.addText('谢谢各位老师、同学聆听 · 欢迎提问与指正', {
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
      s.addText('Q&A 备查：A1 Infra · A2 跨尺度与止损 · A3 全量台账 · A4 Roofline与日志', {
        x: 6.4,
        y: 6.84,
        w: 6.28,
        h: 0.32,
        fontFace: MONO,
        fontSize: 10,
        bold: true,
        color: C.navy,
        align: 'right',
        margin: 0,
      });
      continue;
    }

    // ------------------------------------------------------------------
    // APPENDIX A1 · INFRA & REPRODUCIBILITY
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
          { text: 'WaveSR 233 img/s\n(7.4× DiT)', options: { fontFace: MONO, bold: true, color: C.teal, fontSize: 9.5 } },
          { text: '按实测显存选批；b128 (34.7% MFU) 验证卷积硬件潜力' },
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
          '# 1. 免训练物理诊断探针',
          'python diffusion/oracle.py --scale 2',
          '',
          '# 2. 构建 31.23 GB 零拷贝 memmap (21 s)',
          'python exp/build_memmap.py --split train',
          '',
          '# 3. 烧卡前全模型 tiling_gate 门禁',
          'python exp/tiling_gate.py --all-models',
          '',
          '# 4. WaveSR 正式主结果 (无投影+TTA: 34.41 dB)',
          'python diffusion/eval_official.py \\',
          '  --ckpt ckpts/wavesr_b64_haar8_muon.pt --tta 8',
          '',
          '# 5. 探索性低频一致 (+WD-DCP: 34.46 dB)',
          'python diffusion/eval_official.py \\',
          '  --ckpt ckpts/wavesr_b64_haar8_muon.pt \\',
          '  --wddcp-eta 0.12 --tta 8',
        ].join('\n'),
        {
          x: 8.4,
          y: 2.02,
          w: 4.2,
          h: 3.45,
          fontFace: MONO,
          fontSize: 8.8,
          color: C.ink,
          lineSpacingMultiple: 1.24,
          margin: 0,
        }
      );
      s.addText('全量原始记录固化于 docs/results/RESULT_LEDGER.md 与 docs/INFRA.md', {
        x: 8.4,
        y: 5.54,
        w: 4.2,
        h: 0.34,
        fontFace: FONT,
        fontSize: 9.2,
        bold: true,
        color: C.muted,
        margin: 0,
      });

      addTakeawayFooter(s, meta);
      continue;
    }

    // ------------------------------------------------------------------
    // APPENDIX A3 · FULL 12-MODEL STRATIFIED LEDGER & TEAM ATTRIBUTION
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
          const isPrimary = r.tier === 'primary';
          const isExp = r.tier === 'exploratory';
          const isUnet = r.tier === 'unet';
          const bg = isPrimary ? C.tintBlue : isExp ? C.tintAmber : isUnet ? C.tintTeal : C.white;
          const bold = isPrimary || isUnet || isExp;
          return [
            { text: `${r.name}  (${r.tag})`, options: { fill: { color: bg }, bold, color: isPrimary ? C.navy : isExp ? C.amber : isUnet ? C.teal : C.ink } },
            { text: r.params, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.pretrain, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.realSamples, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.hours, options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            { text: r.psnrRaw.toFixed(2), options: { fill: { color: bg }, align: 'right', fontFace: MONO } },
            {
              text: r.psnrTta !== null ? r.psnrTta.toFixed(2) : '—',
              options: { fill: { color: bg }, align: 'right', fontFace: MONO, bold, color: isPrimary ? C.navy : C.ink },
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
        fontSize: 9.0,
        color: C.body,
        border: { pt: 0.5, color: C.lineLight },
        valign: 'middle',
        colW: [3.35, 0.82, 0.76, 0.8, 0.7, 1.05, 1.12, 1.15, 1.24, 1.243],
      });

      s.addText(
        '* 含 3.2M BSRGAN 退化预训练（4.5h）+ 1.28M 真实微调（1.6h）；† 早停点实测；§ 推理低频一致投影扩展（η=0.12，高频增量 0.000000）；‡ 41.2M 跨预算参考；GT MANIQA = 0.3273。',
        {
          x: 0.55,
          y: 5.76,
          w: 12.233,
          h: 0.28,
          fontFace: FONT,
          fontSize: 8.6,
          color: C.muted,
          margin: 0,
        }
      );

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
    // APPENDIX A4 · ROOFLINE + ZERO-INIT CONVERGENCE LOG
    // ------------------------------------------------------------------
    if (meta.id === 'appendix_roofline_log') {
      addStandardHeader(s, meta, clockLabel, pageLabel);

      const roofPng = path.join(PPT_CHARTS_DIR, 'roofline_shape.png');
      const fig7 = path.join(DOC_FIGS_DIR, 'fig7_train_loss_curves.png');

      s.addShape(pptx.ShapeType.rect, {
        x: 0.55,
        y: 1.4,
        w: 7.35,
        h: 4.62,
        fill: { color: C.white },
        line: { color: C.line, width: 0.8 },
      });
      if (fs.existsSync(roofPng)) {
        const br = fitBox(roofPng, 0.65, 1.5, 7.15, 4.42);
        s.addImage({ path: roofPng, x: br.x, y: br.y, w: br.w, h: br.h });
      }

      s.addShape(pptx.ShapeType.rect, {
        x: 8.1,
        y: 1.4,
        w: 4.683,
        h: 4.62,
        fill: { color: C.white },
        line: { color: C.line, width: 0.8 },
      });
      if (fs.existsSync(fig7)) {
        const b7 = fitBox(fig7, 8.2, 1.5, 4.483, 3.78);
        s.addImage({ path: fig7, x: b7.x, y: b7.y, w: b7.w, h: b7.h });
      }
      s.addText('图 A-4 · 真实训练收敛日志（阶段 A）：无零初始化初期跌至 26.69 dB；零初始化头第 0 步稳站 31.73 dB 平滑爬升。', {
        x: 8.22,
        y: 5.36,
        w: 4.44,
        h: 0.58,
        fontFace: FONT,
        fontSize: 9.2,
        color: C.body,
        margin: 0,
      });

      addTakeawayFooter(s, meta);
      continue;
    }

    // ------------------------------------------------------------------
    // STANDARD CONTENT SLIDES (P02–P08 & A2) WITH CRISP 1680x630 PNG CHART
    // ------------------------------------------------------------------
    addStandardHeader(s, meta, clockLabel, pageLabel);

    if (meta.chartId) {
      const chartPng = path.join(PPT_CHARTS_DIR, `${meta.chartId}.png`);
      if (!fs.existsSync(chartPng)) {
        throw new Error(`Missing chart PNG plate: ${chartPng}`);
      }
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
  console.log(`✓ Built 14-slide (10 main + 4 Q&A) pure-white HarmonyOS Sans PPTX -> ${outRoot} & ${outPub}`);
}

async function main() {
  buildScriptMarkdown();
  await buildPptx();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
