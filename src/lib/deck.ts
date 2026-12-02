export interface ScriptSegment {
  slideCode: string; // e.g., "P01"
  title: string;
  durationSec: number | null;
  body: string;
}

export function clampSlideIndex(index: number, total: number): number {
  if (total <= 0) return 0;
  if (index < 0) return 0;
  if (index >= total) return total - 1;
  return index;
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
    const match = trimmed.match(/^##\s+(P\d{2})\s*·\s*(.+)$/);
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

export function formatDuration(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  if (mins <= 0) return `${secs} 秒`;
  return secs === 0 ? `${mins} 分` : `${mins} 分 ${secs} 秒`;
}
