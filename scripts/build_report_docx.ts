import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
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
const PUB_DIR = path.join(ROOT, 'public');
const PUB_DL = path.join(PUB_DIR, 'downloads');

const FONT_ZH = 'HarmonyOS Sans SC';
const FONT_MONO = 'Consolas';
const NAVY = '143A73';
const INK = '0F172A';
const BODY = '1E293B';
const MUTED = '475569';
const BORDER_HEX = 'CBD5E1';

function pngSize(filePath: string) {
  const buf = fs.readFileSync(filePath);
  const w = buf.readUInt32BE(16);
  const h = buf.readUInt32BE(20);
  return { w, h };
}

function cleanMathText(s: string): string {
  return s
    .replace(/\\operatorname\{([^}]+)\}/g, '$1')
    .replace(/\\mathrm\{([^}]+)\}/g, '$1')
    .replace(/\\text\{([^}]+)\}/g, '$1')
    .replace(/\\mathcal\{([^}]+)\}/g, '$1')
    .replace(/\\hat\{([^}]+)\}/g, '$1̂')
    .replace(/\\sum_\{([^}]+)\}/g, 'Σ_{$1}')
    .replace(/\\lambda/g, 'λ')
    .replace(/\\eta/g, 'η')
    .replace(/\\epsilon/g, 'ε')
    .replace(/\\theta/g, 'θ')
    .replace(/\\Delta/g, 'Δ')
    .replace(/\\times/g, '×')
    .replace(/\\in/g, '∈')
    .replace(/\\to/g, '→')
    .replace(/\\qquad/g, '    ')
    .replace(/\\,|\\!/g, ' ')
    .replace(/\\left|\\right/g, '')
    .replace(/\\_/g, '_')
    .replace(/\\\*/g, '*')
    .trim();
}

function inlineRuns(raw: string, baseColor = BODY, baseSize = 21): TextRun[] {
  const runs: TextRun[] = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(raw)) !== null) {
    if (m.index > last) {
      runs.push(
        new TextRun({
          text: raw.slice(last, m.index).replace(/\\\*/g, '*'),
          font: FONT_ZH,
          size: baseSize,
          color: baseColor,
        })
      );
    }
    const tok = m[0];
    if (tok.startsWith('**') && tok.endsWith('**')) {
      runs.push(
        new TextRun({
          text: tok.slice(2, -2).replace(/\\\*/g, '*'),
          font: FONT_ZH,
          size: baseSize,
          bold: true,
          color: INK,
        })
      );
    } else if (tok.startsWith('`') && tok.endsWith('`')) {
      runs.push(
        new TextRun({
          text: tok.slice(1, -1),
          font: FONT_MONO,
          size: baseSize - 2,
          color: NAVY,
        })
      );
    } else if (tok.startsWith('$') && tok.endsWith('$')) {
      runs.push(
        new TextRun({
          text: cleanMathText(tok.slice(1, -1)),
          font: FONT_MONO,
          size: baseSize - 1,
          italics: true,
          color: NAVY,
        })
      );
    }
    last = regex.lastIndex;
  }
  if (last < raw.length) {
    runs.push(
      new TextRun({
        text: raw.slice(last).replace(/\\\*/g, '*'),
        font: FONT_ZH,
        size: baseSize,
        color: baseColor,
      })
    );
  }
  return runs;
}

function buildTable(lines: string[]): Table {
  const parseRow = (line: string) =>
    line
      .trim()
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((c) => c.trim());

  const headers = parseRow(lines[0]);
  const dataRows = lines.slice(2).map(parseRow);

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map(
      (h) =>
        new TableCell({
          shading: { type: ShadingType.SOLID, color: NAVY, fill: NAVY },
          margins: { top: 90, bottom: 90, left: 100, right: 100 },
          children: [
            new Paragraph({
              alignment: AlignmentType.LEFT,
              children: [
                new TextRun({
                  text: h.replace(/\*\*/g, '').replace(/`/g, '').replace(/\$/g, ''),
                  font: FONT_ZH,
                  size: 18,
                  bold: true,
                  color: 'FFFFFF',
                }),
              ],
            }),
          ],
        })
    ),
  });

  const bodyRows = dataRows.map(
    (cells, rIdx) =>
      new TableRow({
        children: cells.map(
          (cell) =>
            new TableCell({
              shading:
                rIdx % 2 === 1
                  ? { type: ShadingType.SOLID, color: 'F8FAFC', fill: 'F8FAFC' }
                  : undefined,
              margins: { top: 70, bottom: 70, left: 100, right: 100 },
              children: [
                new Paragraph({
                  children: inlineRuns(cell, BODY, 18),
                }),
              ],
            })
        ),
      })
  );

  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 6, color: NAVY },
      bottom: { style: BorderStyle.SINGLE, size: 6, color: NAVY },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 3, color: BORDER_HEX },
      left: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
      right: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
      insideVertical: { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' },
    },
    rows: [headerRow, ...bodyRows],
  });
}

async function main() {
  fs.mkdirSync(PUB_DL, { recursive: true });
  const mdPath = path.join(ROOT, 'RealSR_实验报告.md');
  const md = fs.readFileSync(mdPath, 'utf-8');
  fs.writeFileSync(path.join(PUB_DL, 'RealSR_实验报告.md'), md, 'utf-8');

  const lines = md.split(/\r?\n/);
  const children: Array<Paragraph | Table> = [];

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed || trimmed === '---') {
      i++;
      continue;
    }

    // Display math block $$ ... $$
    if (trimmed === '$$') {
      const mathLines: string[] = [];
      i++;
      while (i < lines.length && lines[i].trim() !== '$$') {
        mathLines.push(lines[i]);
        i++;
      }
      i++;
      children.push(
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { before: 120, after: 120 },
          shading: { type: ShadingType.SOLID, color: 'F8FAFC', fill: 'F8FAFC' },
          children: [
            new TextRun({
              text: cleanMathText(mathLines.join(' ')),
              font: FONT_MONO,
              size: 21,
              bold: true,
              color: NAVY,
            }),
          ],
        })
      );
      continue;
    }

    // Code block ```
    if (trimmed.startsWith('```')) {
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      i++;
      children.push(
        new Paragraph({
          spacing: { before: 100, after: 120 },
          shading: { type: ShadingType.SOLID, color: 'F8FAFC', fill: 'F8FAFC' },
          border: {
            left: { style: BorderStyle.SINGLE, size: 12, color: NAVY },
          },
          children: codeLines.flatMap((cl, idx) => [
            new TextRun({
              text: cl,
              font: FONT_MONO,
              size: 17,
              color: INK,
              break: idx > 0 ? 1 : 0,
            }),
          ]),
        })
      );
      continue;
    }

    // Image ![alt](src)
    const imgMatch = trimmed.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imgMatch) {
      const alt = imgMatch[1];
      const src = imgMatch[2];
      const rel = src.startsWith('/') ? src.slice(1) : src;
      const diskPath = path.join(PUB_DIR, rel);
      if (fs.existsSync(diskPath)) {
        const { w, h } = pngSize(diskPath);
        const targetW = 580;
        const targetH = Math.round((targetW * h) / w);
        children.push(
          new Paragraph({
            alignment: AlignmentType.CENTER,
            spacing: { before: 140, after: 60 },
            children: [
              new ImageRun({
                data: fs.readFileSync(diskPath),
                transformation: { width: targetW, height: targetH },
                type: 'png',
              }),
            ],
          })
        );
        children.push(
          new Paragraph({
            alignment: AlignmentType.CENTER,
            spacing: { before: 20, after: 160 },
            children: [
              new TextRun({
                text: `图：${alt}`,
                font: FONT_ZH,
                size: 18,
                color: MUTED,
              }),
            ],
          })
        );
      }
      i++;
      continue;
    }

    // Table
    if (trimmed.startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().startsWith('|')) {
      const tableLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i]);
        i++;
      }
      children.push(buildTable(tableLines));
      children.push(new Paragraph({ spacing: { before: 40, after: 80 }, children: [] }));
      continue;
    }

    // Headings
    if (trimmed.startsWith('# ')) {
      children.push(
        new Paragraph({
          heading: HeadingLevel.TITLE,
          spacing: { before: 80, after: 180 },
          children: [
            new TextRun({
              text: trimmed.slice(2).trim(),
              font: FONT_ZH,
              size: 36,
              bold: true,
              color: NAVY,
            }),
          ],
        })
      );
      i++;
      continue;
    }
    if (trimmed.startsWith('## ')) {
      children.push(
        new Paragraph({
          heading: HeadingLevel.HEADING_1,
          spacing: { before: 280, after: 120 },
          border: {
            bottom: { style: BorderStyle.SINGLE, size: 6, color: BORDER_HEX },
          },
          children: [
            new TextRun({
              text: trimmed.slice(3).trim(),
              font: FONT_ZH,
              size: 28,
              bold: true,
              color: NAVY,
            }),
          ],
        })
      );
      i++;
      continue;
    }
    if (trimmed.startsWith('### ')) {
      children.push(
        new Paragraph({
          heading: HeadingLevel.HEADING_2,
          spacing: { before: 200, after: 90 },
          children: [
            new TextRun({
              text: trimmed.slice(4).trim(),
              font: FONT_ZH,
              size: 24,
              bold: true,
              color: INK,
            }),
          ],
        })
      );
      i++;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('> ')) {
      const qLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('> ')) {
        qLines.push(lines[i].trim().slice(2));
        i++;
      }
      children.push(
        new Paragraph({
          spacing: { before: 100, after: 120 },
          shading: { type: ShadingType.SOLID, color: 'EFF6FF', fill: 'EFF6FF' },
          border: {
            left: { style: BorderStyle.SINGLE, size: 16, color: NAVY },
          },
          indent: { left: 180, right: 120 },
          children: inlineRuns(qLines.join('  '), NAVY, 20),
        })
      );
      continue;
    }

    // Bullet / numbered list item
    if (trimmed.startsWith('- ') || /^\d+\.\s+/.test(trimmed)) {
      const content = trimmed.startsWith('- ')
        ? `•  ${trimmed.slice(2)}`
        : trimmed;
      children.push(
        new Paragraph({
          spacing: { before: 40, after: 60, line: 340 },
          indent: { left: 260 },
          children: inlineRuns(content, BODY, 21),
        })
      );
      i++;
      continue;
    }

    // Standard paragraph
    children.push(
      new Paragraph({
        spacing: { before: 60, after: 100, line: 360 },
        children: inlineRuns(trimmed, BODY, 21),
      })
    );
    i++;
  }

  const doc = new Document({
    creator: '肖阳、谢志得、曲泽阳、房天乐',
    title: 'WaveSR：面向真实超分辨率的空间—频域归纳偏置设计',
    description: 'RealSR V3 ×2 真实图像超分辨率实验报告',
    sections: [
      {
        properties: {
          page: {
            margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 },
          },
        },
        children,
      },
    ],
  });

  const buf = await Packer.toBuffer(doc);
  const outRoot = path.join(ROOT, 'RealSR_实验报告.docx');
  const outPub = path.join(PUB_DL, 'RealSR_实验报告.docx');
  fs.writeFileSync(outRoot, buf);
  fs.writeFileSync(outPub, buf);
  console.log(`✓ Synced RealSR_实验报告.md & built RealSR_实验报告.docx (${(buf.length / 1024).toFixed(1)} KB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
