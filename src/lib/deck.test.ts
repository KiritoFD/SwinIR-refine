import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildPacingTimeline,
  clampSlideIndex,
  computeMainDurationSec,
  formatClock,
  formatDuration,
  parsePresentationScript,
} from './deck';
import {
  CROSS_SCALE_BOUNDS,
  MAMBA_MATRIX,
  NEGATIVE_ROUTES,
  OFFICIAL_LADDER,
  ROOFLINE_POINTS,
  SLIDES,
  SPECTRAL_OCTAVES,
  TRACEABLE_ABLATIONS,
} from '../data/slidesData';

test('main deck targets exactly 5 minutes (300 seconds) across 13 main slides + 3 appendix slides', () => {
  const mainSlides = SLIDES.filter((s) => !s.isAppendix);
  const appendixSlides = SLIDES.filter((s) => s.isAppendix);
  assert.equal(mainSlides.length, 13);
  assert.equal(appendixSlides.length, 3);
  assert.equal(computeMainDurationSec(SLIDES), 300);
});

test('pacing timeline accumulates monotonically from 00:00 to 05:00', () => {
  const timeline = buildPacingTimeline(SLIDES);
  assert.equal(timeline[0].startSec, 0);
  assert.equal(timeline[12].endSec, 300);
  assert.equal(formatClock(timeline[12].endSec), '05:00');
  assert.equal(formatDuration(300), '5 分');
  assert.equal(timeline[13].durationSec, 0);
  assert.equal(timeline[13].isAppendix, true);
});

test('clampSlideIndex stays within valid bounds', () => {
  assert.equal(clampSlideIndex(-3, 16), 0);
  assert.equal(clampSlideIndex(20, 16), 15);
  assert.equal(clampSlideIndex(5, 16), 5);
  assert.equal(clampSlideIndex(0, 0), 0);
});

test('corrected narrative and iconic punchlines are enforced across slides', () => {
  const allText = SLIDES.map((s) => `${s.title} ${s.quote} ${s.script}`).join('\n');
  // Iconic punchlines preserved
  assert.match(allText, /Attention is not all you need/i);
  assert.match(allText, /Mamba Out/i);
  assert.match(allText, /三体Ⅱ.*蚂蚁/);
  // Corrected MFU & DiT logic: never claim "高 MFU ≠ 高效率"
  assert.doesNotMatch(allText, /高\s*MFU\s*[≠!=]\s*高效率/);
  assert.match(allText, /高\s*MFU\s*就是高效率/);
  assert.match(allText, /不需要.*全局注意力|局部卷积/);
  // Slide 1 states concrete physical properties directly
  assert.match(SLIDES[0].title, /高频.*缺口/);
  assert.match(SLIDES[0].title, /斑块错位/);
});

test('quantitative experimental datasets match RESULT_LEDGER and INFRA truth', () => {
  const wavesr = OFFICIAL_LADDER.find((r) => r.name.includes('主交付'));
  const swinir = OFFICIAL_LADDER.find((r) => r.name.includes('SwinIR'));
  assert.ok(wavesr && swinir);
  assert.equal(wavesr.psnrTta, 34.46);
  assert.equal(Number((wavesr.psnrTta! - swinir.psnrTta!).toFixed(2)), 0.44);

  const highestOctave = SPECTRAL_OCTAVES[SPECTRAL_OCTAVES.length - 1];
  assert.equal(highestOctave.ratio, 0.436);

  const strideAblation = TRACEABLE_ABLATIONS[0];
  assert.equal(strideAblation.delta, 0.55);

  const b128 = ROOFLINE_POINTS.find((p) => p.short === 'U-Net b128');
  const dit = ROOFLINE_POINTS.find((p) => p.short === 'DiT-S 34M');
  assert.ok(b128 && dit);
  assert.equal(b128.mfu, 34.7);
  assert.equal(dit.mfu, 30.8);
  assert.ok(b128.mfu > dit.mfu);

  const x3 = CROSS_SCALE_BOUNDS.find((c) => c.scale.includes('×3'));
  assert.ok(x3);
  assert.equal(x3.gapTo03, 0.87);

  const vdsr = NEGATIVE_ROUTES.find((r) => r.name.includes('VDSR'));
  const mamba154 = NEGATIVE_ROUTES.find((r) => r.name.includes('1.54M'));
  assert.ok(vdsr && mamba154 && vdsr.psnr > mamba154.psnr);
  assert.equal(MAMBA_MATRIX.length, 6);
});

test('parsePresentationScript parses both main and appendix headings', () => {
  const sample = `## P01 · 真实超分的三大物理本性（20 秒）\n第一页讲稿。\n\n## A1 · 附录备查\n附录内容。`;
  const parsed = parsePresentationScript(sample);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].durationSec, 20);
  assert.equal(parsed[1].slideCode, 'A1');
});
