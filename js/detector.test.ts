import test from 'node:test';
import assert from 'node:assert/strict';
import {
  METRIC_DEFINITIONS,
  RESERVOIR_WINDOW_COUNT,
  SAMPLE_AI_TEXT,
  SAMPLE_HUMAN_TEXT,
  analyzeText,
  analyzeWindow,
  buildAdaptiveWindows,
  buildScientificReport,
  buildSummaryText,
  computeMATTR,
  computeNoisyOR,
  computeTextStats,
  computeTrigramRepetition,
  countSyllables,
  extractWords,
  getGaugeColor,
  getVerdict,
  mapBurstinessCVToScore,
  mapClicheScore,
  mapMATTRToScore,
  sanitizeTextForAnalysis,
  segmentSentences,
} from './detector.js';

test('Burstiness Inverse hits exact calibration anchors, excludes <4 word headers, and avoids 0% fallback', () => {
  assert.ok(Math.abs(mapBurstinessCVToScore(0.30) - 0.90) < 1e-6);
  assert.ok(Math.abs(mapBurstinessCVToScore(0.55) - 0.45) < 1e-6);
  assert.ok(Math.abs(mapBurstinessCVToScore(0.85) - 0.05) < 1e-6);
  assert.ok(mapBurstinessCVToScore(0.96) >= 0.05, 'Valid multi-sentence prose should not fall back to 0%');

  // Headers (<4 words) must be excluded so they don't artificially inflate CV
  const withHeaders =
    `Overview\n\n` +
    `This structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.\n` +
    `Key Findings\n\n` +
    `Another structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.\n` +
    `Summary\n\n` +
    `A third structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.`;

  const res = analyzeWindow(withHeaders);
  assert.ok(
    res.scores.uniformity >= 0.9,
    `Expected uniformity >= 0.90 when headers are excluded, got ${res.scores.uniformity} (CV=${res.telemetry.cvLen})`
  );
});

test('MATTR smoothly maps 0.45-0.85 into 15%-90% without clamping valid prose to 0%', () => {
  // Exact 0.45..0.85 bounds stay within [0.15, 0.90]
  assert.ok(Math.abs(mapMATTRToScore(0.45) - 0.15) < 1e-6);
  assert.ok(mapMATTRToScore(0.75) >= 0.88 && mapMATTRToScore(0.75) <= 0.90);
  assert.ok(mapMATTRToScore(0.85) >= 0.15 && mapMATTRToScore(0.85) <= 0.30);
  assert.ok(mapMATTRToScore(0.90) >= 0.15, 'High TTR prose should not clamp to 0%');

  // Construct 100-word sequence with exact 37/50 = 0.74 TTR in every 50-word window
  const highSignalWords: string[] = [];
  for (let i = 0; i < 37; i++) highSignalWords.push(`tok${i}`);
  for (let i = 0; i < 13; i++) highSignalWords.push('the');
  const repeatedBlock = [...highSignalWords, ...highSignalWords];
  const mattrHigh = computeMATTR(repeatedBlock, 50);
  assert.ok(mattrHigh.mattr >= 0.72 && mattrHigh.mattr <= 0.78, `got MATTR ${mattrHigh.mattr}`);
  assert.ok(mattrHigh.score >= 0.80 && mattrHigh.score <= 0.90, `Expected 0.80-0.90, got ${mattrHigh.score}`);

  // All-unique 100 words -> MATTR = 1.0 -> gentle floor 0.15 (never 0%)
  const allUnique = Array.from({ length: 100 }, (_, i) => `unique${i}`);
  assert.ok(computeMATTR(allUnique, 50).score >= 0.15);
});

test('3-Gram repetition scales 1-2 repeats to >=25% and >=2 repeats/100w to >70%', () => {
  // Single repeated trigram in a 120-word passage must scale to >= 25%
  const shortWords = [
    'artificial', 'intelligence', 'systems',
    ...Array.from({ length: 114 }, (_, i) => `term${i}`),
    'artificial', 'intelligence', 'systems',
  ];
  const singleRep = computeTrigramRepetition(shortWords);
  assert.equal(singleRep.extraRepeats, 1);
  assert.ok(singleRep.score >= 0.25, `Expected >=0.25 for 1 repeat, got ${singleRep.score}`);

  // >= 2 repeats per 100 words -> > 0.70
  const filler = Array.from({ length: 82 }, (_, i) => `word${i}`).join(' ');
  const text = `in the system ${filler} in the system alpha beta gamma in the system.`;
  const win = analyzeWindow(text);
  assert.ok(win.telemetry.repeatsPer100 >= 2.0, `Expected >=2 repeats/100w, got ${win.telemetry.repeatsPer100}`);
  assert.ok(win.scores.ngramRepetition > 0.70, `Expected > 0.70, got ${win.scores.ngramRepetition}`);
});

test('Capitalized words, acronyms, NBSP normalization, and Cliche density calibration work accurately', () => {
  const raw = 'AI\u00A0and\u00A0LLM tools like ChatGPT at NASA in the USA are ever-evolving.';
  const clean = sanitizeTextForAnalysis(raw);
  assert.equal(clean.includes('\u00A0'), false);

  const tokens = extractWords(raw);
  const raws = tokens.map((t) => t.raw);
  assert.ok(raws.includes('AI'));
  assert.ok(raws.includes('LLM'));
  assert.ok(raws.includes('ChatGPT'));
  assert.ok(raws.includes('NASA'));
  assert.ok(raws.includes('USA'));
  assert.ok(raws.includes('ever-evolving'));
  assert.equal(tokens.length, 13);

  // Cliche calibration: 1 match/100w = 25%, 4+ matches/100w >= 90%
  assert.ok(Math.abs(mapClicheScore(1.0) - 0.25) < 1e-6);
  assert.ok(mapClicheScore(4.0) >= 0.90);
  assert.equal(mapClicheScore(0), 0);
});

test('Noisy-OR aggregation guarantees 0% on zero evidence and 75-95% on 2-3 strong signals', () => {
  const weights = METRIC_DEFINITIONS.map((m) => m.weight);

  // Zero AI patterns -> exact 0
  assert.equal(computeNoisyOR([0, 0, 0, 0, 0, 0, 0, 0], weights), 0);

  // 2 strong signals (Burstiness 0.92 + Multi-LLM Cliche 0.95), all others 0
  const twoStrong = computeNoisyOR([0.92, 0, 0, 0, 0, 0.95, 0, 0], weights) * 100;
  assert.ok(twoStrong >= 75 && twoStrong <= 95, `Expected 75-95% for 2 strong signals, got ${twoStrong.toFixed(1)}%`);

  // 3 strong signals (Burstiness 0.85, MATTR 0.85, Syntax 0.88), all others 0
  const threeStrong = computeNoisyOR([0.85, 0.85, 0, 0, 0, 0, 0.88, 0], weights) * 100;
  assert.ok(threeStrong >= 75 && threeStrong <= 95, `Expected 75-95% for 3 strong signals, got ${threeStrong.toFixed(1)}%`);
});

test('Adaptive Multi-Scale Sampling handles <=300w, 301-25,000w, and 100,000,000+ chars in <50ms', () => {
  // Tier 1: <= 300 words
  const tier1 = buildAdaptiveWindows(SAMPLE_AI_TEXT);
  assert.equal(tier1.strategy, 'single-window');
  assert.equal(tier1.windows.length, 1);

  // Tier 2: 301..25,000 words (~1,000 words)
  const mediumText = Array(7).fill(SAMPLE_AI_TEXT).join('\n\n');
  const tier2 = buildAdaptiveWindows(mediumText);
  assert.equal(tier2.strategy, 'sliding-window');
  assert.ok(tier2.windows.length >= 6);
  const mediumResult = analyzeText(mediumText);
  assert.ok(mediumResult.overallScore >= 80, `Medium AI text should stay high (got ${mediumResult.overallScore}%)`);

  // Tier 3: 100,000,000+ characters (100 MB string!) -> O(1) Stratified Reservoir Sampling in <50ms
  const chunk = SAMPLE_AI_TEXT + '\n\n';
  const repeatCount = Math.ceil(100_000_000 / chunk.length);
  const massiveText = chunk.repeat(repeatCount);
  // Materialize V8 lazy ConsString rope before timing so we measure analyzeText itself (browsers supply flat strings)
  massiveText.indexOf('__flatten__');
  assert.ok(massiveText.length >= 100_000_000, `Expected >=100M chars, got ${massiveText.length}`);

  // Warm up V8 JIT on a short sample so the benchmark measures steady-state runtime, not cold bytecode startup
  for (let i = 0; i < 6; i++) {
    analyzeText(mediumText);
  }

  const t0 = performance.now();
  const massiveResult = analyzeText(massiveText);
  const elapsed = performance.now() - t0;

  assert.equal(massiveResult.sampling.strategy, 'stratified-reservoir');
  assert.equal(massiveResult.sampling.windowCount, RESERVOIR_WINDOW_COUNT);
  assert.ok(elapsed < 50, `Expected 100M+ char analysis in <50ms, took ${elapsed.toFixed(2)}ms`);
  assert.ok(
    massiveResult.overallScore >= 80,
    `Expected scale-invariant high AI score on 100M+ AI doc, got ${massiveResult.overallScore}%`
  );
  assert.equal(massiveResult.isExcerpt, true);
});

test('Scale invariance: 100M-char Human document still scores Likely Human without distortion', () => {
  const secondPart =
    `By noon the rain finally slowed into a thin drizzle along Elm Avenue. I grabbed a sandwich from the deli near the station. My coworker Maya had already taken the corner booth by the fogged-up window, spreading three crumpled receipts and a yellow notepad across the sticky table while arguing with her landlord over voicemail about a leaky radiator pipe upstairs. We ate fast. Nobody wanted to miss the one o'clock demo with the hardware team, mostly because Dave hates waiting when his test rig is warmed up and humming on the bench.\n\n` +
    `After work I stopped by the hardware shop anyway to price out a cheap blade grinder, though I knew I'd probably regret buying the plastic kind. They only had two boxes left on the bottom shelf. Both looked flimsy, so I walked out with a pack of brass screws and a tiny roll of painter's tape instead. That's usually how my errands go on rainy weekdays when I'm tired and don't bring a list.\n\n`;
  const chapter = SAMPLE_HUMAN_TEXT + '\n\n' + secondPart;
  const massiveHuman = chapter.repeat(Math.ceil(100_000_000 / chapter.length));
  massiveHuman.indexOf('__flatten__');
  const t0 = performance.now();
  const res = analyzeText(massiveHuman);
  const elapsed = performance.now() - t0;

  assert.equal(res.sampling.strategy, 'stratified-reservoir');
  assert.ok(elapsed < 50, `Expected 100M+ human analysis in <50ms, took ${elapsed.toFixed(2)}ms`);
  assert.ok(
    res.overallScore <= 25,
    `Expected low AI score on 100M+ human doc, got ${res.overallScore}% (metrics: ${JSON.stringify(res.metrics.map((m) => [m.id, m.score]))})`
  );
});

test('AI sample and synthetic AI test text produce non-zero scores across ALL 8 metrics; Human sample stays Likely Human', () => {
  const ai = analyzeText(SAMPLE_AI_TEXT);
  assert.ok(ai.overallScore >= 76, `Expected AI sample >= 76%, got ${ai.overallScore}%`);
  assert.equal(ai.verdict.label, 'High AI Probability');
  for (const m of ai.metrics) {
    assert.ok(m.score > 0, `Expected metric ${m.id} > 0% on SAMPLE_AI_TEXT, got ${m.score}%`);
  }
  assert.ok(ai.highlightCounts.buzzword >= 10);
  assert.ok(ai.highlightCounts.syntax >= 3);
  assert.ok(ai.highlightCounts.punctuation >= 2);
  assert.ok(ai.highlightCounts.sentence >= 2);
  assert.ok(ai.highlightCounts.trigram >= 2);

  // Synthetic AI text with acronyms (AI, LLM, ChatGPT, NASA, USA), NBSPs, and 5 uniform sentences
  const syntheticAi =
    `In\u00A0today's digital landscape, organizations across the USA leverage AI and LLM tools like ChatGPT to streamline complex operational workflows — ensuring consistent performance at scale.\n\n` +
    `Moreover, research teams at NASA underscore how modern enterprise systems foster transparency, reliability, and efficiency across modern enterprise systems; these comprehensive frameworks optimize critical decisions.\n\n` +
    `Furthermore, not only do automated models elevate everyday productivity across modern enterprise systems, but also they empower engineers to navigate intricate technical challenges with remarkable precision:\n` +
    `- Seamless collaboration across distributed engineering groups\n` +
    `- Holistic governance that safeguards institutional accountability`;
  const synRes = analyzeText(syntheticAi);
  assert.ok(synRes.overallScore >= 85, `Expected synthetic AI >= 85%, got ${synRes.overallScore}%`);
  for (const m of synRes.metrics) {
    assert.ok(m.score > 0, `Expected metric ${m.id} > 0% on synthetic AI text, got ${m.score}%`);
  }

  // Verify no non-punctuation span splits a word mid-token
  let prevEnd = 0;
  for (const span of ai.inlineSpans) {
    assert.ok(span.start >= prevEnd);
    assert.ok(span.end > span.start && span.end <= ai.annotatedText.length);
    if (span.type !== 'punctuation') {
      const before = span.start > 0 ? ai.annotatedText[span.start - 1] : ' ';
      const after = span.end < ai.annotatedText.length ? ai.annotatedText[span.end] : ' ';
      assert.ok(
        !/[A-Za-z]/.test(before) && !/[A-Za-z]/.test(after),
        `Span "${ai.annotatedText.slice(span.start, span.end)}" split a word mid-token`
      );
    }
    prevEnd = span.end;
  }

  const human = analyzeText(SAMPLE_HUMAN_TEXT);
  assert.ok(
    human.overallScore <= 20,
    `Expected Human sample <= 20%, got ${human.overallScore}% (metrics: ${JSON.stringify(human.metrics.map((m) => [m.id, m.score]))})`
  );
  assert.equal(human.verdict.label, 'Likely Human');
});

test('Gauge color progression, syllables, sentence segmentation, and report builders work cleanly', () => {
  assert.equal(getGaugeColor(0, 'dark'), '#FFFFFF');
  assert.equal(getGaugeColor(20, 'light'), '#64748B');
  assert.equal(getGaugeColor(35, 'dark'), '#FACC15');
  assert.equal(getGaugeColor(65, 'dark'), '#F97316');
  assert.equal(getGaugeColor(90, 'dark'), '#EF4444');
  assert.equal(getVerdict(10).label, 'Likely Human');
  assert.equal(countSyllables('meticulous') >= 3, true);
  assert.equal(segmentSentences('Dr. Smith measured 3.14 liters. Then he left!').length, 2);

  const ai = analyzeText(SAMPLE_AI_TEXT);
  const stats = computeTextStats(SAMPLE_AI_TEXT);
  assert.ok(stats.characters >= 100);
  const report = buildScientificReport(ai, SAMPLE_AI_TEXT);
  const summary = buildSummaryText(ai);
  assert.match(report, /Noisy-OR/);
  assert.match(report, /MATTR/);
  assert.match(summary, /Noisy-OR/);
});
