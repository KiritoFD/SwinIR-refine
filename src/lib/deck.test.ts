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
  NEGATIVE_ROUTES,
  OFFICIAL_LADDER,
  ROOFLINE_POINTS,
  SLIDES,
  SPECTRAL_OCTAVES,
  TRACEABLE_ABLATIONS,
} from '../data/slidesData';

test('main deck targets exactly 5 minutes (300 seconds) across 9 main slides', () => {
  const mainSlides = SLIDES.filter((s) => !s.isAppendix);
  const appendixSlides = SLIDES.filter((s) => s.isAppendix);
  assert.equal(mainSlides.length, 9);
  assert.equal(appendixSlides.length, 3);
  assert.equal(computeMainDurationSec(SLIDES), 300);
});

test('pacing timeline accumulates monotonically from 00:00 to 05:00', () => {
  const timeline = buildPacingTimeline(SLIDES);
  assert.equal(timeline[0].startSec, 0);
  assert.equal(timeline[8].endSec, 300);
  assert.equal(formatClock(timeline[8].endSec), '05:00');
  assert.equal(formatDuration(300), '5 分');
  assert.equal(timeline[9].durationSec, 0);
  assert.equal(timeline[9].isAppendix, true);
});

test('clampSlideIndex stays within valid bounds', () => {
  assert.equal(clampSlideIndex(-3, 12), 0);
  assert.equal(clampSlideIndex(15, 12), 11);
  assert.equal(clampSlideIndex(5, 12), 5);
  assert.equal(clampSlideIndex(0, 0), 0);
});

test('key iconic punchlines are preserved across slides', () => {
  const allText = SLIDES.map((s) => `${s.title} ${s.quote} ${s.script}`).join('\n');
  assert.match(allText, /Attention is not all you need/i);
  assert.match(allText, /Mamba Out/i);
  assert.match(allText, /三体Ⅱ.*蚂蚁/);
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

  const x3 = CROSS_SCALE_BOUNDS.find((c) => c.scale.includes('×3'));
  assert.ok(x3);
  assert.equal(x3.gapTo03, 0.87);

  const vdsr = NEGATIVE_ROUTES.find((r) => r.name.includes('VDSR'));
  const mamba154 = NEGATIVE_ROUTES.find((r) => r.name.includes('1.54M'));
  assert.ok(vdsr && mamba154 && vdsr.psnr > mamba154.psnr);
});

test('parsePresentationScript parses both main and appendix headings', () => {
  const sample = `## P01 · 封面破题（25 秒）\n第一页讲稿。\n\n## A1 · 附录备查\n附录内容。`;
  const parsed = parsePresentationScript(sample);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].durationSec, 25);
  assert.equal(parsed[1].slideCode, 'A1');
});
