export interface TocItem {
  id: string;
  level: 2 | 3;
  text: string;
}

export type MarkdownBlock =
  | { type: 'heading'; level: 1 | 2 | 3 | 4; id: string; text: string }
  | { type: 'paragraph'; text: string }
  | { type: 'blockquote'; lines: string[] }
  | { type: 'code'; lang: string; content: string }
  | { type: 'math'; content: string }
  | { type: 'list'; ordered: boolean; items: string[] }
  | { type: 'table'; headers: string[]; rows: string[][] }
  | { type: 'figure'; src: string; alt: string; caption?: string }
  | { type: 'hr' };

export function slugifyHeading(text: string, index: number): string {
  const clean = text
    .replace(/[`*_~]/g, '')
    .replace(/[^\u4e00-\u9fa5a-zA-Z0-9\s-]/g, '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, '-');
  return clean ? `sec-${index}-${clean.slice(0, 36)}` : `sec-${index}`;
}

export function normalizeAssetPath(src: string): string {
  const trimmed = src.trim();
  if (trimmed.startsWith('docs/figs/')) {
    return `/figs/${trimmed.slice('docs/figs/'.length)}`;
  }
  if (trimmed.startsWith('./docs/figs/')) {
    return `/figs/${trimmed.slice('./docs/figs/'.length)}`;
  }
  return trimmed;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells: string[] = [];
  let current = '';
  let inCode = false;
  let inMath = false;

  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (ch === '`' && !inMath) {
      inCode = !inCode;
      current += ch;
    } else if (ch === '$' && !inCode) {
      inMath = !inMath;
      current += ch;
    } else if (ch === '|' && !inCode && !inMath) {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|?[\s:-]+\|[\s|:-]*$/.test(trimmed) && trimmed.includes('-');
}

export function parseMarkdown(markdown: string): {
  blocks: MarkdownBlock[];
  toc: TocItem[];
} {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const blocks: MarkdownBlock[] = [];
  const toc: TocItem[] = [];
  let headingCounter = 0;
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^---+$/.test(trimmed)) {
      blocks.push({ type: 'hr' });
      i++;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push({ type: 'code', lang, content: codeLines.join('\n') });
      continue;
    }

    // Display math block $$ ... $$
    if (trimmed.startsWith('$$')) {
      if (trimmed.endsWith('$$') && trimmed.length > 4) {
        blocks.push({ type: 'math', content: trimmed.slice(2, -2).trim() });
        i++;
        continue;
      }
      const mathLines: string[] = [];
      const firstRest = trimmed.slice(2).trim();
      if (firstRest) mathLines.push(firstRest);
      i++;
      while (i < lines.length && !lines[i].trim().endsWith('$$')) {
        mathLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) {
        const last = lines[i].trim().slice(0, -2).trim();
        if (last) mathLines.push(last);
        i++;
      }
      blocks.push({ type: 'math', content: mathLines.join('\n').trim() });
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length as 1 | 2 | 3 | 4;
      const text = headingMatch[2].trim();
      headingCounter++;
      const id = slugifyHeading(text, headingCounter);
      blocks.push({ type: 'heading', level, id, text });
      if (level === 2 || level === 3) {
        toc.push({ id, level, text });
      }
      i++;
      continue;
    }

    // Standalone image / figure ![alt](src) optionally followed by italic caption
    const imgMatch = trimmed.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imgMatch) {
      const alt = imgMatch[1].trim();
      const src = normalizeAssetPath(imgMatch[2]);
      let caption: string | undefined;
      let nextIdx = i + 1;
      while (nextIdx < lines.length && !lines[nextIdx].trim()) {
        nextIdx++;
      }
      if (nextIdx < lines.length) {
        const nextTrim = lines[nextIdx].trim();
        const capMatch = nextTrim.match(/^\*([^*].*)\*$/);
        if (capMatch && (capMatch[1].startsWith('图') || capMatch[1].startsWith('Figure'))) {
          caption = capMatch[1].trim();
          i = nextIdx + 1;
        } else {
          i++;
        }
      } else {
        i++;
      }
      blocks.push({ type: 'figure', src, alt, caption });
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      blocks.push({ type: 'blockquote', lines: quoteLines });
      continue;
    }

    // Markdown table
    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = splitTableRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes('|') && !lines[i].trim().startsWith('#')) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      blocks.push({ type: 'table', headers, rows });
      continue;
    }

    // Unordered or ordered list
    const isUl = /^[-*]\s+/.test(trimmed);
    const isOl = /^\d+\.\s+/.test(trimmed);
    if (isUl || isOl) {
      const items: string[] = [];
      while (i < lines.length) {
        const cur = lines[i].trim();
        if (isUl && /^[-*]\s+/.test(cur)) {
          items.push(cur.replace(/^[-*]\s+/, ''));
          i++;
        } else if (isOl && /^\d+\.\s+/.test(cur)) {
          items.push(cur.replace(/^\d+\.\s+/, ''));
          i++;
        } else {
          break;
        }
      }
      blocks.push({ type: 'list', ordered: isOl, items });
      continue;
    }

    // Paragraph (join contiguous plain lines)
    const paraLines: string[] = [trimmed];
    i++;
    while (i < lines.length) {
      const next = lines[i].trim();
      if (
        !next ||
        next.startsWith('#') ||
        next.startsWith('>') ||
        next.startsWith('```') ||
        next.startsWith('$$') ||
        /^---+$/.test(next) ||
        /^!\[/.test(next) ||
        /^[-*]\s+/.test(next) ||
        /^\d+\.\s+/.test(next) ||
        (next.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(next);
      i++;
    }
    blocks.push({ type: 'paragraph', text: paraLines.join(' ') });
  }

  return { blocks, toc };
}
