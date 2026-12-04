import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ARCH_EVIDENCE_CHAIN,
  ATTENTION_INTERACTIONS,
  CAPACITY_VS_BIAS_CONTRAST,
  CONTROLLED_ABLATIONS,
  CROSS_SCALE_BOUNDS,
  FOUR_PILLARS,
  MAMBA_CORE_FOUR,
  MFU_SEPARATED_CONFIGS,
  OFFICIAL_LADDER,
  SLIDES,
  SPECTRAL_OCTAVES,
  WAVELET_BASIS_COMPARE,
} from '../data/slidesData';
import {
  buildPacingTimeline,
  clampSlideIndex,
  computeMainDurationSec,
  formatClock,
  formatDuration,
  parsePresentationScript,
} from './deck';

test('main deck targets exactly 5 minutes (300s) across 10 main slides + 4 appendix slides', () => {
  const mainSlides = SLIDES.filter((s) => !s.isAppendix);
  const appendixSlides = SLIDES.filter((s) => s.isAppendix);
  assert.equal(mainSlides.length, 10);
  assert.equal(appendixSlides.length, 4);
  assert.equal(computeMainDurationSec(SLIDES), 300);
});

test('pacing timeline accumulates monotonically from 00:00 to 05:00', () => {
  const timeline = buildPacingTimeline(SLIDES);
  assert.equal(timeline[0].startSec, 0);
  assert.equal(timeline[9].endSec, 300);
  assert.equal(formatClock(timeline[9].endSec), '05:00');
  assert.equal(formatDuration(300), '5 分');
  assert.equal(timeline[10].durationSec, 0);
  assert.equal(timeline[10].isAppendix, true);
});

test('clampSlideIndex stays within valid bounds', () => {
  assert.equal(clampSlideIndex(-3, 14), 0);
  assert.equal(clampSlideIndex(20, 14), 13);
  assert.equal(clampSlideIndex(5, 14), 5);
  assert.equal(clampSlideIndex(0, 0), 0);
});

test('four scientific pillars and required phrasing are enforced; banned overclaims removed from main slides', () => {
  assert.equal(FOUR_PILLARS.length, 4);
  const mainText = SLIDES.filter((s) => !s.isAppendix)
    .map((s) => `${s.title} ${s.subtitle} ${s.quote} ${s.keyTakeaways.join(' ')} ${s.script}`)
    .join('\n');

  // Four pillars + key slogans present
  assert.match(mainText, /Attention is not all you need/);
  assert.match(mainText, /Convolution for Precision, Attention for Context/);
  assert.match(mainText, /Inductive bias over brute-force scaling/);
  assert.match(mainText, /保相位一步，胜过四倍扩参/);
  assert.match(mainText, /Space to U-Net, Frequency to Haar/);
  assert.match(mainText, /Mamba Out!/);
  assert.match(mainText, /三体Ⅱ.*蚂蚁/);

  // Banned overclaims and outdated slogans strictly absent from main slides
  assert.doesNotMatch(mainText, /高\s*MFU\s*就是高效率/);
  assert.doesNotMatch(mainText, /全面碾压/);
  assert.doesNotMatch(mainText, /Bitter Lesson/i);
  assert.doesNotMatch(mainText, /中低频.*完全重建/);
  assert.doesNotMatch(mainText, /证明景深导致斑块错位/);
  assert.doesNotMatch(mainText, /接近物理性能上限/);
  assert.doesNotMatch(mainText, /约\s*25×/);
  // Mamba MFU/OOM/10.3h excluded from main slides
  assert.doesNotMatch(mainText, /3\.6%|50\.3\s*GB|10\.3\s*h/);
});

test('quantitative datasets preserve strict stratification and RESULT_LEDGER accuracy', () => {
  // Primary 34.41 vs exploratory 34.46 stratified
  const primary = OFFICIAL_LADDER.find((r) => r.tier === 'primary');
  const exploratory = OFFICIAL_LADDER.find((r) => r.tier === 'exploratory');
  const swinir = OFFICIAL_LADDER.find((r) => r.name.includes('SwinIR'));
  assert.ok(primary && exploratory && swinir);
  assert.equal(primary.psnrTta, 34.41);
  assert.equal(exploratory.psnrTta, 34.46);
  assert.equal(swinir.psnrTta, 34.02);

  // Attention pairwise reduction 16x and 256x
  assert.equal(ATTENTION_INTERACTIONS[0].pairs / ATTENTION_INTERACTIONS[1].pairs, 16);
  assert.equal(ATTENTION_INTERACTIONS[0].pairs / ATTENTION_INTERACTIONS[2].pairs, 256);

  // 5M U-Net beats 34M DiT-S
  assert.ok(ARCH_EVIDENCE_CHAIN[1].psnr > ARCH_EVIDENCE_CHAIN[0].psnr);

  // MFU configs strictly separated (b128 34.7 vs DiT 30.8 vs b64 20.0)
  assert.equal(MFU_SEPARATED_CONFIGS.length, 3);
  assert.equal(MFU_SEPARATED_CONFIGS[0].mfu, 34.7);
  assert.equal(MFU_SEPARATED_CONFIGS[1].mfu, 30.8);
  assert.equal(MFU_SEPARATED_CONFIGS[2].mfu, 20.0);

  // Stride-1 (+0.55) vs 4x scaling (+0.05)
  assert.equal(CAPACITY_VS_BIAS_CONTRAST[0].delta, 0.55);
  assert.equal(CAPACITY_VS_BIAS_CONTRAST[2].delta, 0.05);

  // Spectral gap & wavelet basis
  assert.equal(SPECTRAL_OCTAVES[SPECTRAL_OCTAVES.length - 1].ratio, 0.436);
  assert.equal(WAVELET_BASIS_COMPARE[0].psnr, 34.31);
  assert.equal(WAVELET_BASIS_COMPARE[WAVELET_BASIS_COMPARE.length - 1].psnr, 33.85);

  // Mamba strictly 4 controlled rows
  assert.equal(MAMBA_CORE_FOUR.length, 4);
  assert.equal(MAMBA_CORE_FOUR[0].psnr, 33.97);
  assert.equal(MAMBA_CORE_FOUR[1].psnr, 33.68);
  assert.equal(MAMBA_CORE_FOUR[2].psnr, 33.42);
  assert.equal(MAMBA_CORE_FOUR[3].psnr, 31.68);

  assert.equal(CONTROLLED_ABLATIONS.length, 8);
  assert.equal(CROSS_SCALE_BOUNDS[1].gapTo03, 0.87);
});

test('parsePresentationScript parses both main and appendix headings', () => {
  const sample = `## P01 · WaveSR：回归二维物理逆问题（15 秒）\n第一页讲稿。\n\n## A1 · 附录备查\n附录内容。`;
  const parsed = parsePresentationScript(sample);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].durationSec, 15);
  assert.equal(parsed[1].slideCode, 'A1');
});
