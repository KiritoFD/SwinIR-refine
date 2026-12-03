export interface ScriptSegment {
  slideCode: string; // e.g., "P01"
  title: string;
  durationSec: number | null;
  body: string;
}

export interface PacingEntry {
  code: string;
  title: string;
  startSec: number;
  endSec: number;
  durationSec: number;
  isAppendix: boolean;
}

export function clampSlideIndex(index: number, total: number): number {
  if (total <= 0) return 0;
  if (index < 0) return 0;
  if (index >= total) return total - 1;
  return index;
}

export function computeMainDurationSec(
  slides: ReadonlyArray<{ durationSec: number; isAppendix: boolean }>
): number {
  return slides
    .filter((s) => !s.isAppendix)
    .reduce((acc, s) => acc + Math.max(0, s.durationSec), 0);
}

export function buildPacingTimeline(
  slides: ReadonlyArray<{ code: string; title: string; durationSec: number; isAppendix: boolean }>
): PacingEntry[] {
  let cursor = 0;
  return slides.map((s) => {
    if (s.isAppendix) {
      return {
        code: s.code,
        title: s.title,
        startSec: cursor,
        endSec: cursor,
        durationSec: 0,
        isAppendix: true,
      };
    }
    const startSec = cursor;
    const endSec = cursor + s.durationSec;
    cursor = endSec;
    return {
      code: s.code,
      title: s.title,
      startSec,
      endSec,
      durationSec: s.durationSec,
      isAppendix: false,
    };
  });
}

export function formatClock(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatDuration(totalSeconds: number): string {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  if (mins <= 0) return `${secs} 秒`;
  return secs === 0 ? `${mins} 分` : `${mins} 分 ${secs} 秒`;
}

export function parsePresentationScript(markdown: string): ScriptSegment[] {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const segments: ScriptSegment[] = [];
  let current: ScriptSegment | null = null;
  let bodyLines: string[] = [];

  const flush = () => {
    if (current) {
      current.body = bodyLines.join('\n').trim();
      segments.push(current);
      current = null;
      bodyLines = [];
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    const match = trimmed.match(/^##\s+(P\d{2}|A\d)\s*·\s*(.+)$/);
    if (match) {
      flush();
      const slideCode = match[1];
      let rawTitle = match[2].trim();
      let durationSec: number | null = null;
      const durMatch = rawTitle.match(/[（(](\d+)\s*秒[）)]\s*$/);
      if (durMatch) {
        durationSec = Number.parseInt(durMatch[1], 10);
        rawTitle = rawTitle.replace(/[（(]\d+\s*秒[）)]\s*$/, '').trim();
      }
      current = { slideCode, title: rawTitle, durationSec, body: '' };
      continue;
    }

    if (current && trimmed !== '---') {
      bodyLines.push(line);
    }
  }
  flush();

  return segments;
}

export function computeTotalDurationSec(segments: ScriptSegment[]): number {
  return segments.reduce((acc, seg) => acc + (seg.durationSec ?? 0), 0);
}
