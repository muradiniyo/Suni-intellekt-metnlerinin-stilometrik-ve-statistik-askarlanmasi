import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LOGISTIC_COEFFICIENTS,
  LOGISTIC_INTERCEPT,
  METRIC_DEFINITIONS,
  RESERVOIR_WINDOW_COUNT,
  SAMPLE_AI_TEXT,
  SAMPLE_HUMAN_TEXT,
  analyzeComplexPunctuation,
  analyzeText,
  analyzeWindow,
  buildAdaptiveWindows,
  buildScientificReport,
  buildSummaryText,
  computeLogisticProbability,
  computeMATTR,
  computeTextStats,
  computeTrigramRepetition,
  countSyllables,
  extractWords,
  getGaugeColor,
  getVerdict,
  mapBurstinessCVToScore,
  mapClicheScore,
  mapMATTRToScore,
  mapParagraphBurstinessCVToScore,
  sanitizeTextForAnalysis,
  segmentSentences,
} from './detector.js';

test('Burstiness Inverse calibrates sentence & paragraph CV, excludes <4 word headers, and avoids 0% fallback', () => {
  assert.ok(Math.abs(mapBurstinessCVToScore(0.30) - 0.90) < 1e-6);
  assert.ok(Math.abs(mapBurstinessCVToScore(0.55) - 0.45) < 1e-6);
  assert.ok(Math.abs(mapBurstinessCVToScore(0.85) - 0.05) < 1e-6);
  assert.ok(mapBurstinessCVToScore(0.96) >= 0.05, 'Valid multi-sentence prose should not fall back to 0%');

  // Paragraph CV calibration: uniform blocks score high, varied paragraphs score low
  assert.ok(mapParagraphBurstinessCVToScore(0.04) === 1.0);
  assert.ok(mapParagraphBurstinessCVToScore(0.50) === 0.05);

  // Headers (<4 words) must be excluded so they don't artificially inflate CV
  const withHeaders =
    `Overview\n\n` +
    `This structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.\n\n` +
    `Key Findings\n\n` +
    `Another structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.\n\n` +
    `Summary\n\n` +
    `A third structured sentence contains exactly sixteen ordinary words arranged in a steady predictable prose cadence.`;

  const res = analyzeWindow(withHeaders);
  assert.ok(res.telemetry.paraCV !== null && res.telemetry.paraCV < 0.05);
  assert.ok(
    res.scores.uniformity >= 0.9,
    `Expected uniformity >= 0.90 when headers are excluded and paragraphs are uniform, got ${res.scores.uniformity} (sentCV=${res.telemetry.cvLen}, paraCV=${res.telemetry.paraCV})`
  );
});

test('MATTR smoothly maps 0.45-0.85 into 15%-90% without clamping valid prose to 0%', () => {
  assert.ok(Math.abs(mapMATTRToScore(0.45) - 0.15) < 1e-6);
  assert.ok(mapMATTRToScore(0.75) >= 0.88 && mapMATTRToScore(0.75) <= 0.90);
  assert.ok(mapMATTRToScore(0.85) >= 0.15 && mapMATTRToScore(0.85) <= 0.30);
  assert.ok(mapMATTRToScore(0.90) >= 0.15, 'High TTR prose should not clamp to 0%');

  const highSignalWords: string[] = [];
  for (let i = 0; i < 37; i++) highSignalWords.push(`tok${i}`);
  for (let i = 0; i < 13; i++) highSignalWords.push('the');
  const repeatedBlock = [...highSignalWords, ...highSignalWords];
  const mattrHigh = computeMATTR(repeatedBlock, 50);
  assert.ok(mattrHigh.mattr >= 0.72 && mattrHigh.mattr <= 0.78, `got MATTR ${mattrHigh.mattr}`);
  assert.ok(mattrHigh.score >= 0.80 && mattrHigh.score <= 0.90, `Expected 0.80-0.90, got ${mattrHigh.score}`);

  const allUnique = Array.from({ length: 100 }, (_, i) => `unique${i}`);
  assert.ok(computeMATTR(allUnique, 50).score >= 0.15);
});

test('3-Gram repetition scales 1-2 repeats to >=25% and >=2 repeats/100w to >70%', () => {
  const shortWords = [
    'artificial', 'intelligence', 'systems',
    ...Array.from({ length: 114 }, (_, i) => `term${i}`),
    'artificial', 'intelligence', 'systems',
  ];
  const singleRep = computeTrigramRepetition(shortWords);
  assert.equal(singleRep.extraRepeats, 1);
  assert.ok(singleRep.score >= 0.25, `Expected >=0.25 for 1 repeat, got ${singleRep.score}`);

  const filler = Array.from({ length: 82 }, (_, i) => `word${i}`).join(' ');
  const text = `in the system ${filler} in the system alpha beta gamma in the system.`;
  const win = analyzeWindow(text);
  assert.ok(win.telemetry.repeatsPer100 >= 2.0, `Expected >=2 repeats/100w, got ${win.telemetry.repeatsPer100}`);
  assert.ok(win.scores.ngramRepetition > 0.70, `Expected > 0.70, got ${win.scores.ngramRepetition}`);
});

test('Typographic Signature (S5) ignores standard punctuation & math symbols and weights em/en-dash 1.5x', () => {
  const mathAndStandard =
    'Consider the equation: f(x) = a + b - c * d / e; x < y > 0. Compute ∑(i) and ∏(j): done!';
  const mathRes = analyzeComplexPunctuation(mathAndStandard);
  assert.equal(mathRes.dashCount, 0);
  assert.equal(mathRes.otherComplexCount, 0);
  assert.equal(mathRes.weightedCount, 0);

  const complexProse =
    'Systems scale — smoothly across nodes – while teams monitor logs… (see appendix note).';
  const complexRes = analyzeComplexPunctuation(complexProse);
  assert.equal(complexRes.dashCount, 2); // em-dash + en-dash
  assert.equal(complexRes.otherComplexCount, 2); // ellipsis + prose parentheses
  assert.ok(Math.abs(complexRes.weightedCount - (2 * 1.5 + 2 * 1.0)) < 1e-6);
});

test('Impersonal Tone (S8) gives first-person pronouns 1.5x-2x stronger human reduction weight than contractions', () => {
  const baseWords = Array.from({ length: 97 }, (_, i) => `word${i}`).join(' ');
  const pronounText = `I went home with my bag and our gear. ${baseWords}.`; // 3 first-person pronouns
  const contractionText = `It don't matter isn't it won't happen. ${baseWords}.`; // 3 contractions

  const pRes = analyzeWindow(pronounText);
  const cRes = analyzeWindow(contractionText);

  assert.equal(pRes.telemetry.firstPersonCount, 3);
  assert.equal(pRes.telemetry.contractionCount, 0);
  assert.equal(cRes.telemetry.firstPersonCount, 0);
  assert.equal(cRes.telemetry.contractionCount, 3);

  const pronounReduction = 1 - pRes.scores.impersonalTone;
  const contractionReduction = 1 - cRes.scores.impersonalTone;
  const ratio = pronounReduction / contractionReduction;
  assert.ok(
    ratio >= 1.5 && ratio <= 2.0,
    `Expected first-person reduction ratio within [1.5, 2.0], got ${ratio.toFixed(2)}`
  );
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

  assert.ok(Math.abs(mapClicheScore(1.0) - 0.25) < 1e-6);
  assert.ok(mapClicheScore(4.0) >= 0.90);
  assert.equal(mapClicheScore(0), 0);
});

test('Version 3.2 Logistic Regression + Sigmoid matches exact coefficients and intercept', () => {
  assert.equal(LOGISTIC_INTERCEPT, -1.5);
  assert.deepEqual(LOGISTIC_COEFFICIENTS, [
    0.9564, -2.7712, -2.7156, 2.1218, -0.9009, -0.1303, 2.2902, 1.6504,
  ]);
  assert.equal(METRIC_DEFINITIONS.length, 8);

  // Zero vector -> z = -1.5000 -> sigmoid(-1.5) = 18.24% (Likely Human band 0-20%)
  const zeroRes = computeLogisticProbability([0, 0, 0, 0, 0, 0, 0, 0]);
  assert.ok(Math.abs(zeroRes.z - -1.5) < 1e-9);
  assert.ok(Math.abs(zeroRes.probability - 1 / (1 + Math.exp(1.5))) < 1e-9);

  // Strong positive AI vector -> high probability
  const highAi = computeLogisticProbability([0.9, 0.15, 0.2, 0.85, 0.2, 0.8, 0.95, 0.9]);
  const expectedZ =
    -1.5 +
    0.9564 * 0.9 -
    2.7712 * 0.15 -
    2.7156 * 0.2 +
    2.1218 * 0.85 -
    0.9009 * 0.2 -
    0.1303 * 0.8 +
    2.2902 * 0.95 +
    1.6504 * 0.9;
  assert.ok(Math.abs(highAi.z - expectedZ) < 1e-9);
  assert.ok(highAi.probability * 100 >= 95);
});

test('Adaptive Multi-Scale Sampling handles <=300w, 301-25,000w, and 100,000,000+ chars in <50ms', () => {
  const tier1 = buildAdaptiveWindows(SAMPLE_AI_TEXT);
  assert.equal(tier1.strategy, 'single-window');
  assert.equal(tier1.windows.length, 1);

  const mediumText = Array(7).fill(SAMPLE_AI_TEXT).join('\n\n');
  const tier2 = buildAdaptiveWindows(mediumText);
  assert.equal(tier2.strategy, 'sliding-window');
  assert.ok(tier2.windows.length >= 6);
  const mediumResult = analyzeText(mediumText);
  assert.ok(mediumResult.overallScore >= 60, `Medium AI text should stay elevated (got ${mediumResult.overallScore}%)`);

  const chunk = SAMPLE_AI_TEXT + '\n\n';
  const repeatCount = Math.ceil(100_000_000 / chunk.length);
  const massiveText = chunk.repeat(repeatCount);
  massiveText.indexOf('__flatten__');
  assert.ok(massiveText.length >= 100_000_000, `Expected >=100M chars, got ${massiveText.length}`);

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
    Math.abs(massiveResult.overallScore - mediumResult.overallScore) <= 5,
    `Expected scale-invariant AI score matching medium doc (${mediumResult.overallScore}%), got ${massiveResult.overallScore}%`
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
  // Warm steady-state reservoir pass once before timing
  analyzeText(chapter.repeat(250));
  const t0 = performance.now();
  const res = analyzeText(massiveHuman);
  const elapsed = performance.now() - t0;

  assert.equal(res.sampling.strategy, 'stratified-reservoir');
  assert.ok(elapsed < 50, `Expected 100M+ human analysis in <50ms, took ${elapsed.toFixed(2)}ms`);
  assert.ok(
    res.overallScore <= 22,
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
  assert.ok(ai.highlightCounts.punctuation >= 1);
  assert.ok(ai.highlightCounts.sentence >= 2);
  assert.ok(ai.highlightCounts.trigram >= 2);

  const syntheticAi =
    `In\u00A0today's digital landscape, organizations across the USA leverage AI and LLM tools like ChatGPT to streamline complex operational workflows — ensuring consistent performance at scale.\n\n` +
    `Moreover, research teams at NASA underscore how modern enterprise systems foster transparency, reliability, and efficiency across modern enterprise systems; these comprehensive frameworks optimize critical decisions.\n\n` +
    `Furthermore, not only do automated models elevate everyday productivity across modern enterprise systems, but also they empower engineers to navigate intricate technical challenges with remarkable precision:\n` +
    `- Seamless collaboration across distributed engineering groups\n` +
    `- Holistic governance that safeguards institutional accountability`;
  const synRes = analyzeText(syntheticAi);
  assert.ok(synRes.overallScore >= 70, `Expected synthetic AI >= 70%, got ${synRes.overallScore}%`);
  for (const m of synRes.metrics) {
    assert.ok(m.score > 0, `Expected metric ${m.id} > 0% on synthetic AI text, got ${m.score}%`);
  }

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

test('Gauge green 0-20% progression, syllables, sentence segmentation, and Version 3.2 report builders work cleanly', () => {
  assert.equal(getGaugeColor(0, 'dark'), '#22C55E');
  assert.equal(getGaugeColor(20, 'light'), '#16A34A');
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
  assert.match(report, /Logistic Regression \+ Sigmoid/);
  assert.match(report, /VERSION 3\.2/);
  assert.equal(report.includes('neyron.az'), false);
  assert.match(report, /MATTR/);
  assert.match(summary, /Logistic Regression \+ Sigmoid/);
  assert.match(summary, /Version 3\.2/);
});
