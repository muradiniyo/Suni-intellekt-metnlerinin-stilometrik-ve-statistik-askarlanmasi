/**
 * AI Text Detector (Version 3.2) — Stylometric and Statistical Detection of Artificial Intelligence-Generated Texts
 * Handles 100 characters up to 100,000,000+ characters in <50ms via
 * Adaptive Multi-Scale Sampling, 8 Length-Invariant Window Metrics, and
 * Calibrated Logistic Regression + Sigmoid Probability Modeling.
 *
 * 100% Client-Side Vanilla ES6+, Zero External APIs, Zero External CDNs.
 */

export const MIN_CHARACTERS = 100;
export const WINDOW_WORDS = 250;
export const SLIDING_STEP_WORDS = 125;
export const SINGLE_WINDOW_MAX_WORDS = 300;
export const SLIDING_MAX_WORDS = 25000;
export const RESERVOIR_WINDOW_COUNT = 100;
export const MASSIVE_CHAR_THRESHOLD = 160000;
export const ANNOTATED_MAX_CHARS = 24000;

export const LOGISTIC_INTERCEPT = -1.5;
export const LOGISTIC_COEFFICIENTS = [
  0.9564,  // S1: Burstiness Inverse
  -2.7712, // S2: MATTR (50-Word Window)
  -2.7156, // S3: 3-Gram Repetition Density
  2.1218,  // S4: Syllable Complexity Uniformity
  -0.9009, // S5: Typographic Signature
  -0.1303, // S6: Multi-LLM Cliche Lexicon
  2.2902,  // S7: Syntactic Parallelism & Rule of 3
  1.6504,  // S8: Impersonal Tone & Contractions
];

export const METRIC_DEFINITIONS = [
  {
    id: 'uniformity',
    name: 'Burstiness Inverse',
    weight: 0.9564,
    weightLabel: 'β₁ = +0.9564',
    description: 'Sentence & paragraph length CV (sd/mean) excluding short headers (<4 words).',
  },
  {
    id: 'lexicalDiversity',
    name: 'MATTR (50-Word Window)',
    weight: -2.7712,
    weightLabel: 'β₂ = -2.7712',
    description: 'Moving-Average Type-Token Ratio calibrated to LLM uniformity (0.72-0.78).',
  },
  {
    id: 'ngramRepetition',
    name: '3-Gram Repetition Density',
    weight: -2.7156,
    weightLabel: 'β₃ = -2.7156',
    description: 'Repeated 3-word sequences per 100 words inside each 250-word window.',
  },
  {
    id: 'syllableComplexity',
    name: 'Syllable Complexity Uniformity',
    weight: 2.1218,
    weightLabel: 'β₄ = +2.1218',
    description: 'Ratio of >=3-syllable words combined with low word-length variance.',
  },
  {
    id: 'punctuationSignature',
    name: 'Typographic Signature',
    weight: -0.9009,
    weightLabel: 'β₅ = -0.9009',
    description: 'Complex punctuation per 100w (em/en-dash 1.5x; ignores . : ; & math symbols).',
  },
  {
    id: 'buzzwordDensity',
    name: 'Multi-LLM Cliche Lexicon',
    weight: -0.1303,
    weightLabel: 'β₆ = -0.1303',
    description: 'ChatGPT, Claude, Gemini, DeepSeek & Grok vocabulary and stock phrases.',
  },
  {
    id: 'syntacticParallelism',
    name: 'Syntactic Parallelism & Rule of 3',
    weight: 2.2902,
    weightLabel: 'β₇ = +2.2902',
    description: 'Paired rhetorical contrasts and triple enumerations (X, Y, and Z).',
  },
  {
    id: 'impersonalTone',
    name: 'Impersonal Tone & Contractions',
    weight: 1.6504,
    weightLabel: 'β₈ = +1.6504',
    description: 'Absence of first-person pronouns (1.8x human weight) and contractions.',
  },
];

/**
 * Comprehensive Multi-LLM single-word lexicon (ChatGPT, Claude, Gemini, DeepSeek, Grok).
 */
export const LLM_BUZZWORDS = new Set([
  'delve', 'delves', 'delving', 'delved',
  'tapestry', 'tapestries',
  'testament',
  'pivotal',
  'underscore', 'underscores', 'underscoring', 'underscored',
  'crucial', 'crucially',
  'moreover',
  'furthermore',
  'streamline', 'streamlines', 'streamlining', 'streamlined',
  'foster', 'fosters', 'fostering', 'fostered',
  'leverage', 'leverages', 'leveraging', 'leveraged',
  'harness', 'harnesses', 'harnessing', 'harnessed',
  'robust', 'robustness',
  'seamless', 'seamlessly',
  'holistic', 'holistically',
  'paradigm', 'paradigms',
  'nuanced',
  'catalyst',
  'elevate', 'elevates', 'elevating', 'elevated',
  'empower', 'empowers', 'empowering', 'empowered',
  'embark', 'embarks', 'embarking', 'embarked',
  'realm', 'realms',
  'landscape', 'landscapes',
  'comprehensive', 'comprehensively',
  'meticulous', 'meticulously',
  'beacon',
  'vibrant',
  'multifaceted',
  'navigate', 'navigates', 'navigating', 'navigated',
  'intricate', 'intricacies',
  'paramount',
  'transformative',
  'synergy', 'synergies',
  'cornerstone',
  'interplay',
  'myriad',
  'plethora',
  'underpin', 'underpins', 'underpinning',
  'illuminate', 'illuminates', 'illuminating',
  'ever-evolving',
  'cutting-edge',
  'game-changer',
  'ultimately',
  'notably',
  'revolutionize', 'revolutionizes', 'revolutionizing', 'revolutionized',
  'unprecedented',
  'optimize', 'optimizes', 'optimizing', 'optimized', 'optimization',
  'facilitate', 'facilitates', 'facilitating', 'facilitated',
  'endeavor', 'endeavors',
  'showcase', 'showcases', 'showcasing',
  'imperative',
  'overarching',
  'groundbreaking',
  'ever-changing',
  'state-of-the-art',
  'unlock', 'unlocks', 'unlocking',
  'spearhead', 'spearheading',
  'bolster', 'bolsters', 'bolstering',
  'augment', 'augments', 'augmenting',
  'resonate', 'resonates', 'resonating',
  'commendable',
  'indispensable',
  'unleash', 'unleashes', 'unleashing',
  'poised',
]);

/**
 * Multi-LLM stock phrases (compiled into one fast regex for O(n) scanning).
 */
export const LLM_CLICHE_PHRASE_LIST = [
  "in today['’]s",
  'when it comes to',
  "it['’]s worth noting",
  'it is worth noting',
  "it['’]s important to note",
  'it is important to note',
  'not only',
  'but also',
  'at the end of the day',
  'plays a pivotal role',
  'plays a crucial role',
  'stands as a testament',
  'in the realm of',
  'in an era of',
  'a testament to',
  'deep dive',
  'in summary',
  'in conclusion',
  'pave the way',
  'paving the way',
  'shed light on',
  'bridge the gap',
  'stay ahead of the curve',
  'rapidly evolving',
];

const LLM_CLICHE_PHRASE_REGEX = new RegExp(
  `\\b(?:${LLM_CLICHE_PHRASE_LIST.join('|')})\\b`,
  'gi'
);

const LLM_CLICHE_PHRASES_LITERAL = [
  "in today's",
  'when it comes to',
  "it's worth noting",
  'it is worth noting',
  "it's important to note",
  'it is important to note',
  'not only',
  'but also',
  'at the end of the day',
  'plays a pivotal role',
  'plays a crucial role',
  'stands as a testament',
  'in the realm of',
  'in an era of',
  'a testament to',
  'deep dive',
  'in summary',
  'in conclusion',
  'pave the way',
  'paving the way',
  'shed light on',
  'bridge the gap',
  'stay ahead of the curve',
  'rapidly evolving',
];

function countLiteralPhrasesFast(lowerText) {
  let count = 0;
  const len = lowerText.length;
  for (let i = 0; i < LLM_CLICHE_PHRASES_LITERAL.length; i++) {
    const phrase = LLM_CLICHE_PHRASES_LITERAL[i];
    const pLen = phrase.length;
    let idx = lowerText.indexOf(phrase);
    while (idx !== -1) {
      const before = idx > 0 ? lowerText.charCodeAt(idx - 1) : 32;
      const after = idx + pLen < len ? lowerText.charCodeAt(idx + pLen) : 32;
      const beforeWord = (before >= 97 && before <= 122) || (before >= 48 && before <= 57);
      const afterWord = (after >= 97 && after <= 122) || (after >= 48 && after <= 57);
      if (!beforeWord && !afterWord) {
        count++;
      }
      idx = lowerText.indexOf(phrase, idx + pLen);
    }
  }
  return count;
}

const FIRST_PERSON_PRONOUNS = new Set([
  'i', 'me', 'my', 'mine', 'myself',
  'we', 'us', 'our', 'ours', 'ourselves',
]);

const CONTRACTION_REGEX =
  /\b(?:i['’]m|i['’]ve|i['’]d|i['’]ll|you['’]re|you['’]ve|you['’]d|you['’]ll|he['’]s|she['’]s|it['’]s|we['’]re|we['’]ve|we['’]d|we['’]ll|they['’]re|they['’]ve|they['’]d|they['’]ll|that['’]s|there['’]s|here['’]s|what['’]s|who['’]s|let['’]s|don['’]t|doesn['’]t|didn['’]t|can['’]t|cannot|won['’]t|wouldn['’]t|couldn['’]t|shouldn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|haven['’]t|hasn['’]t|hadn['’]t|ain['’]t)\b/gi;

const SYNTAX_PATTERNS = [
  {
    label: 'Paired Contrast ("not only ... but also")',
    regex: /\bnot only\b[^.!?;]{2,95}\bbut also\b(?:\s+[a-zA-Z0-9'-]+){1,4}\b/gi,
  },
  {
    label: 'Rhetorical Binary ("whether ... or")',
    regex: /\bwhether\s+(?:it['’]s|it is|you['’]re|you are|we['’]re|we are|one is|they are)\b[^.!?;,]{2,95}\bor\b[^.!?;,]{2,55}\b/gi,
  },
  {
    label: 'Rule of Three Enumeration',
    regex: /\b[a-zA-Z]{3,}(?:-[a-zA-Z]+)?,\s+[a-zA-Z]{3,}(?:-[a-zA-Z]+)?,\s+and\s+[a-zA-Z]{3,}(?:-[a-zA-Z]+)?\b/g,
  },
  {
    label: 'Rhetorical Span ("from ... to ...")',
    regex: /\bfrom\s+[a-zA-Z-]{3,}(?:\s+[a-zA-Z-]{2,}){0,2}\s+to\s+[a-zA-Z-]{3,}(?:\s+[a-zA-Z-]{2,}){0,2}\b/gi,
  },
];

export const SAMPLE_AI_TEXT =
  `Executive Overview\n\n` +
  `In today's digital landscape, modern organizations must delve into emerging operational frameworks to navigate a complex, multifaceted strategic environment. Moreover, when it comes to enterprise transformation, meticulous governance stands as a testament to how automated workflows can underscore pivotal strategic decisions across enterprise systems; these robust systems require comprehensive planning. Whether it's refining internal processes or scaling distributed infrastructure across enterprise systems, teams rely on solutions that are clear, concise, and effective.\n\n` +
  `Furthermore, it's worth noting that building holistic coordination across enterprise systems demands deliberate alignment — particularly when balancing transparency, accountability, and reliability. Not only do structured frameworks streamline everyday decisions, but also they foster long-term resilience across every organizational realm. Ultimately, harnessing nuanced standards acts as a beacon for institutions seeking measurable outcomes:\n` +
  `- Seamless integration across legacy workflows\n` +
  `- Vibrant collaboration that empowers cross-functional teams\n` +
  `- Durable, transparent, and scalable benchmarks in today's digital landscape`;

export const SAMPLE_HUMAN_TEXT =
  `Last Tuesday my old coffee grinder broke right before work. I shook it hard. Then I plugged it into two different wall outlets near the sink, tapped the bottom against the kitchen counter, and waited for the motor to catch like it usually did on cold mornings when the kitchen felt damp. Nothing happened at all. Just a dull buzzing sound and warm dust.\n\n` +
  `I walked down to the corner bakery in the rain without an umbrella, which wasn't my smartest move of the week. Sam handed me a hot paper cup of dark roast. He laughed when I told him my morning had already peaked at 6:40, and then we spent a good five minutes trading complaints about how strangely humid November felt this year and why the city bus on Fourth Street always splashes straight through the crosswalk puddle right when people step off the curb.\n\n` +
  `Honestly, I've been meaning to replace that grinder since last spring. I still haven't picked one. Maybe I'll borrow my sister's little hand mill for a few days until I find something compact that actually fits beside my toaster, or maybe I'll just keep strolling over to that bakery whenever it isn't pouring.`;

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function round1(val) {
  return Math.round(val * 10) / 10;
}

/**
 * Compute statistical median of a numeric array (deterministic).
 */
export function computeMedian(values) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Normalize non-breaking spaces (\u00A0 -> " "), zero-width chars, and CRLF line endings
 * for background analysis without mutating any visible DOM formatting.
 */
export function sanitizeTextForAnalysis(text) {
  const raw = String(text || '');
  if (!raw) return '';
  if (raw.length > MASSIVE_CHAR_THRESHOLD) {
    // O(1) guard: massive texts are sanitized per sampled 250-word window
    return raw;
  }
  return raw
    .replace(/\u00A0/g, ' ')
    .replace(/[\u200B\u200C\u200D\uFEFF]/g, '')
    .replace(/\r\n?/g, '\n');
}

/**
 * Extract words (including ALL-CAPS acronyms like AI, LLM, USA, NASA and mixed-case
 * terms like ChatGPT) with exact character offsets, converting to lowercase only
 * for normalized dictionary and n-gram comparisons.
 */
export function extractWords(text) {
  const cleanText = sanitizeTextForAnalysis(text);
  const words = [];
  const regex = /\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b/g;
  let match;
  while ((match = regex.exec(cleanText)) !== null) {
    words.push({
      raw: match[0],
      normalized: match[0].toLowerCase().replace(/’/g, "'"),
      start: match.index,
      end: match.index + match[0].length,
    });
  }
  return words;
}

const SYLLABLE_CACHE = new Map();
const RE_EM_DASH = /—|–|--/g;
const RE_ELLIPSIS = /…|\.{3}/g;
const RE_PROSE_PARENS = /\([A-Za-z][^()\n]{3,}\)|\[[A-Za-z][^\[\]\n]{3,}\]/g;
const RE_COMPLEX_UNICODE = /[§¶‽†‡«»]/g;
const RE_STANDARD_AND_MATH_FILTER = /[.,:;!?=+\-*/∑∏<>≤≥≠≈±×÷√∞∫∂∆^%~|\\]/g;
const RE_WORD_TOKEN = /\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b/g;

/**
 * Deterministic English syllable estimator with bounded O(1) memoization cache.
 */
export function countSyllables(rawWord) {
  const key = String(rawWord || '').toLowerCase();
  const cached = SYLLABLE_CACHE.get(key);
  if (cached !== undefined) return cached;

  const clean = key.replace(/[^a-z]/g, '');
  if (!clean) return 0;
  if (clean.length <= 3) {
    if (SYLLABLE_CACHE.size < 20000) SYLLABLE_CACHE.set(key, 1);
    return 1;
  }

  let word = clean;
  if (word.endsWith('e') && !word.endsWith('le')) {
    word = word.slice(0, -1);
  } else if (word.endsWith('le') && word.length > 2 && /[aeiouy]/.test(word[word.length - 3])) {
    word = word.slice(0, -1);
  }

  if (word.endsWith('ed') && word.length > 4 && !/[td]ed$/.test(word)) {
    word = word.slice(0, -2);
  } else if (word.endsWith('es') && word.length > 4 && !/(?:s|sh|ch|x|z|c|g)es$/.test(word)) {
    word = word.slice(0, -2);
  }

  const vowelGroups = word.match(/[aeiouy]+/g);
  let count = vowelGroups ? vowelGroups.length : 1;

  if (/(?:ia|io|ua|eo|iu)/.test(word)) {
    count += 1;
  }
  if (/tion$|sion$/.test(clean)) {
    count = Math.max(1, count - 1);
  }

  const finalCount = Math.max(1, count);
  if (SYLLABLE_CACHE.size < 20000) SYLLABLE_CACHE.set(key, finalCount);
  return finalCount;
}

/**
 * Segment text into sentences while preserving exact start/end offsets and line-break headers.
 */
export function segmentSentences(text) {
  const sentences = [];
  if (!text || !text.trim()) {
    return sentences;
  }

  const abbrevPattern = /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|a\.m|p\.m|Fig|No)\.\s*$/i;
  let start = 0;
  const len = text.length;

  function pushSlice(sliceStart, sliceEnd) {
    const slice = text.slice(sliceStart, sliceEnd);
    if (slice.trim().length > 0) {
      const leadingTrim = slice.length - slice.trimStart().length;
      const trimmed = slice.trim();
      const words = extractWords(trimmed);
      if (words.length > 0) {
        sentences.push({
          text: trimmed,
          start: sliceStart + leadingTrim,
          end: sliceStart + leadingTrim + trimmed.length,
          words,
        });
      }
    }
  }

  for (let i = 0; i < len; i++) {
    const ch = text[i];

    // Treat single or double newline as a boundary for headers/list lines
    if (ch === '\n') {
      pushSlice(start, i);
      while (i + 1 < len && text[i + 1] === '\n') {
        i++;
      }
      start = i + 1;
      continue;
    }

    if (ch === '.' || ch === '!' || ch === '?') {
      let j = i;
      while (j + 1 < len && (text[j + 1] === '.' || text[j + 1] === '!' || text[j + 1] === '?')) {
        j++;
      }
      while (j + 1 < len && /["'”’)\]]/.test(text[j + 1])) {
        j++;
      }

      const nextChar = text[j + 1];
      const atBoundary = nextChar === undefined || /\s/.test(nextChar);
      if (!atBoundary) {
        continue;
      }

      if (ch === '.' && i > 0 && /\d/.test(text[i - 1]) && /\d/.test(text[i + 1] || '')) {
        continue;
      }

      const candidate = text.slice(start, j + 1);
      if (ch === '.' && abbrevPattern.test(candidate)) {
        continue;
      }

      pushSlice(start, j + 1);
      i = j;
      start = j + 1;
    }
  }

  if (start < len) {
    pushSlice(start, len);
  }

  return sentences;
}

/**
 * 1. Burstiness Inverse (0.0 - 1.0)
 * Excludes short headers (<4 words); piecewise linear mapping on CV = sd/mean:
 *   CV <= 0.10 -> 1.00
 *   CV = 0.30  -> 0.90
 *   CV = 0.55  -> 0.45
 *   CV >= 0.85 -> 0.05 (never drops to 0% on valid multi-sentence prose)
 */
export function mapBurstinessCVToScore(cv) {
  if (!Number.isFinite(cv) || cv < 0) return 0;
  if (cv <= 0.10) return 1.0;
  if (cv <= 0.30) {
    return 1.0 - ((cv - 0.10) / 0.20) * 0.10;
  }
  if (cv <= 0.55) {
    return 0.90 - ((cv - 0.30) / 0.25) * 0.45;
  }
  if (cv <= 0.85) {
    return 0.45 - ((cv - 0.55) / 0.30) * 0.40;
  }
  return 0.05;
}

/**
 * Paragraph-length burstiness mapping: uniform AI paragraph blocks (CV <= 0.12)
 * score high while organic variable paragraph lengths (CV >= 0.45) score low.
 */
export function mapParagraphBurstinessCVToScore(cv) {
  if (!Number.isFinite(cv) || cv < 0) return 0;
  if (cv <= 0.06) return 1.0;
  if (cv <= 0.12) {
    return 1.0 - ((cv - 0.06) / 0.06) * 0.20;
  }
  if (cv <= 0.25) {
    return 0.80 - ((cv - 0.12) / 0.13) * 0.45;
  }
  if (cv <= 0.45) {
    return 0.35 - ((cv - 0.25) / 0.20) * 0.30;
  }
  return 0.05;
}

/**
 * Smooth MATTR calibration mapping standard English TTR/MATTR (0.45 - 0.85)
 * into [0.15, 0.90] (15% - 90%) peaking on the LLM uniformity band [0.72, 0.78]
 * without clamping valid prose to 0%.
 */
export function mapMATTRToScore(mattr) {
  if (!Number.isFinite(mattr) || mattr <= 0) return 0;
  if (mattr >= 0.72 && mattr <= 0.78) {
    const distFromCenter = Math.abs(mattr - 0.75) / 0.03;
    return clamp(0.90 - distFromCenter * 0.08, 0.15, 0.90);
  }
  if (mattr >= 0.45 && mattr < 0.72) {
    return clamp(0.15 + ((mattr - 0.45) / 0.27) * 0.67, 0.15, 0.82);
  }
  if (mattr > 0.78 && mattr <= 0.85) {
    return clamp(0.82 - ((mattr - 0.78) / 0.07) * 0.67, 0.15, 0.82);
  }
  return 0.15;
}

/**
 * 3-Gram Repetition calibration:
 * - 0 repeats -> 0.0
 * - 1-2 repeats in short/medium text -> >= 0.25 (25%+)
 * - >= 2 repeats per 100 words -> >= 0.75 (> 70%)
 */
export function mapTrigramScore(extraRepeats, totalWords) {
  if (extraRepeats <= 0 || totalWords <= 2) return 0;
  const repeatsPer100 = (extraRepeats / totalWords) * 100;
  if (repeatsPer100 >= 2.0) {
    return clamp(0.75 + ((repeatsPer100 - 2.0) / 2.0) * 0.25, 0.75, 1.0);
  }
  if (extraRepeats === 1) {
    return clamp(Math.max(0.28, (repeatsPer100 / 2.0) * 0.75), 0.28, 0.75);
  }
  return clamp(Math.max(0.45, 0.28 + (repeatsPer100 / 2.0) * 0.47), 0.45, 0.75);
}

/**
 * Compute 3-gram repetition from a cleaned lowercase word array
 * (words[i] + " " + words[i + 1] + " " + words[i + 2]).
 */
export function computeTrigramRepetition(lowercaseWords) {
  const n = lowercaseWords.length;
  if (n < 3) return { extraRepeats: 0, repeatsPer100: 0, score: 0 };
  const seen = new Set();
  let extraRepeats = 0;
  for (let i = 0; i < n - 2; i++) {
    const trigram = `${lowercaseWords[i]} ${lowercaseWords[i + 1]} ${lowercaseWords[i + 2]}`;
    if (seen.has(trigram)) extraRepeats++;
    else seen.add(trigram);
  }
  const repeatsPer100 = (extraRepeats / n) * 100;
  return {
    extraRepeats,
    repeatsPer100,
    score: mapTrigramScore(extraRepeats, n),
  };
}

/**
 * Multi-LLM Cliche Density calibration:
 * - 0 matches -> 0%
 * - 1 match per 100 words -> 25%
 * - 4+ matches per 100 words -> 92% - 100% (90%+)
 */
export function mapClicheScore(clichePer100) {
  if (!Number.isFinite(clichePer100) || clichePer100 <= 0) return 0;
  if (clichePer100 < 1.0) {
    return clamp(clichePer100 * 0.25, 0, 0.25);
  }
  if (clichePer100 <= 4.0) {
    return clamp(0.25 + ((clichePer100 - 1.0) / 3.0) * 0.67, 0.25, 0.92);
  }
  return clamp(0.92 + ((clichePer100 - 4.0) / 1.0) * 0.08, 0.92, 1.0);
}

/**
 * 2. Moving-Average Type-Token Ratio (MATTR) with 50-word sliding window (O(N)).
 */
export function computeMATTR(normalizedWords, windowSize = 50) {
  const n = normalizedWords.length;
  if (n === 0) return { mattr: 0, score: 0 };

  let mattr = 0;
  if (n <= windowSize) {
    const unique = new Set(normalizedWords).size;
    mattr = unique / n;
  } else {
    const freq = new Map();
    let distinct = 0;
    for (let i = 0; i < windowSize; i++) {
      const w = normalizedWords[i];
      const prev = freq.get(w) || 0;
      if (prev === 0) distinct++;
      freq.set(w, prev + 1);
    }

    let sumTTR = distinct / windowSize;
    const steps = n - windowSize;
    for (let i = 0; i < steps; i++) {
      const outWord = normalizedWords[i];
      const inWord = normalizedWords[i + windowSize];

      const outCount = freq.get(outWord) - 1;
      if (outCount === 0) {
        freq.delete(outWord);
        distinct--;
      } else {
        freq.set(outWord, outCount);
      }

      const inCount = freq.get(inWord) || 0;
      if (inCount === 0) distinct++;
      freq.set(inWord, inCount + 1);

      sumTTR += distinct / windowSize;
    }
    mattr = sumTTR / (steps + 1);
  }

  return { mattr, score: mapMATTRToScore(mattr) };
}

/**
 * Version 3.2 Calibrated Logistic Regression + Sigmoid Model:
 *   z = -1.5000 + (0.9564 * S1) - (2.7712 * S2) - (2.7156 * S3) + (2.1218 * S4)
 *               - (0.9009 * S5) - (0.1303 * S6) + (2.2902 * S7) + (1.6504 * S8)
 *   P_AI = 1 / (1 + Math.exp(-z))
 */
export function computeLogisticProbability(metricScoresNormalized, coefficients = LOGISTIC_COEFFICIENTS, intercept = LOGISTIC_INTERCEPT) {
  let z = intercept;
  for (let i = 0; i < coefficients.length; i++) {
    const s = clamp(metricScoresNormalized[i] || 0, 0, 1);
    z += coefficients[i] * s;
  }
  const probability = clamp(1 / (1 + Math.exp(-z)), 0, 1);
  return { z, probability };
}

/**
 * Extract complex punctuation marks while strictly ignoring standard punctuation
 * (., :, ;, ,, !, ?) and mathematical/formula symbols (=, +, -, *, /, ∑, ∏, <, >, etc.).
 * Em-dashes (—) and en-dashes (–) receive 1.5x weight (+50% impact).
 */
export function analyzeComplexPunctuation(text) {
  const source = String(text || '');
  if (!source) {
    return { dashCount: 0, otherComplexCount: 0, weightedCount: 0 };
  }

  let dashCount = 0;
  let otherComplexCount = 0;

  // Match em-dash (—), en-dash (–), or double-hyphen (--) before stripping single '-' math minus
  const dashMatches = source.match(RE_EM_DASH);
  if (dashMatches) {
    dashCount = dashMatches.length;
  }

  // Fast guard before regex replacements for ellipsis, prose parentheses, and special Unicode marks
  const mayHaveComplexOther =
    source.indexOf('(') !== -1 ||
    source.indexOf('[') !== -1 ||
    source.indexOf('…') !== -1 ||
    source.indexOf('...') !== -1 ||
    RE_COMPLEX_UNICODE.test(source);

  if (mayHaveComplexOther) {
    const withoutDashes = dashCount > 0 ? source.replace(RE_EM_DASH, ' ') : source;
    const ellipsisMatches = withoutDashes.match(RE_ELLIPSIS);
    if (ellipsisMatches) {
      otherComplexCount += ellipsisMatches.length;
    }

    // Filter out ellipsis, standard punctuation (. , : ; ! ?), and math/formula symbols
    const filtered = withoutDashes
      .replace(RE_ELLIPSIS, ' ')
      .replace(RE_STANDARD_AND_MATH_FILTER, ' ');

    const parenMatches = filtered.match(RE_PROSE_PARENS);
    if (parenMatches) {
      otherComplexCount += parenMatches.length;
    }

    RE_COMPLEX_UNICODE.lastIndex = 0;
    const unicodeMatches = filtered.match(RE_COMPLEX_UNICODE);
    if (unicodeMatches) {
      otherComplexCount += unicodeMatches.length;
    }
  }

  const weightedCount = dashCount * 1.5 + otherComplexCount * 1.0;
  return {
    dashCount,
    otherComplexCount,
    weightedCount,
  };
}

const CONTRACTION_SET = new Set([
  "i'm", "i've", "i'd", "i'll",
  "you're", "you've", "you'd", "you'll",
  "he's", "she's", "it's",
  "we're", "we've", "we'd", "we'll",
  "they're", "they've", "they'd", "they'll",
  "that's", "there's", "here's", "what's", "who's", "let's",
  "don't", "doesn't", "didn't", "can't", 'cannot', "won't",
  "wouldn't", "couldn't", "shouldn't", "isn't", "aren't",
  "wasn't", "weren't", "haven't", "hasn't", "hadn't", "ain't",
]);

const ABBREV_WORDS = new Set([
  'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'fig', 'no',
]);

const MATTR_FREQ_BUF = new Uint16Array(1024);
const WORD_FLAGS_CACHE = new Map();
const REUSABLE_WORD_ID_MAP = new Map();
const REUSABLE_WORD_IDS = new Uint16Array(512);
const REUSABLE_WORD_LENS = new Uint16Array(512);
const TG_TABLE_SIZE = 1024;
const TG_TABLE_MASK = TG_TABLE_SIZE - 1;
const REUSABLE_TG_KEYS = new Int32Array(TG_TABLE_SIZE);
const REUSABLE_TG_GEN = new Uint32Array(TG_TABLE_SIZE);
let trigramGeneration = 1;

function getWordFlags(norm, wLen) {
  let flags = WORD_FLAGS_CACHE.get(norm);
  if (flags !== undefined) return flags;
  flags = 0;
  if (wLen >= 5 && countSyllables(norm) >= 3) flags |= 1;
  if (LLM_BUZZWORDS.has(norm)) flags |= 2;
  if (FIRST_PERSON_PRONOUNS.has(norm)) flags |= 4;
  if (CONTRACTION_SET.has(norm)) flags |= 8;
  if (WORD_FLAGS_CACHE.size < 40000) {
    WORD_FLAGS_CACHE.set(norm, flags);
  }
  return flags;
}

/**
 * Analyze a single bounded text window (<= 250-300 words) in a single pass
 * using cached word bitmasks, dense word IDs, reusable Uint16Array MATTR,
 * and open-addressed 27-bit integer 3-gram hashing (zero per-window GC).
 */
export function analyzeWindow(windowText) {
  let normalizedInput = String(windowText || '').toLowerCase();
  if (normalizedInput.includes('\u00A0')) {
    normalizedInput = normalizedInput.replace(/\u00A0/g, ' ');
  }
  if (normalizedInput.includes('’')) {
    normalizedInput = normalizedInput.replace(/’/g, "'");
  }
  if (normalizedInput.includes('\r')) {
    normalizedInput = normalizedInput.replace(/\r\n?/g, '\n');
  }

  const len = normalizedInput.length;
  REUSABLE_WORD_ID_MAP.clear();
  const wordIdMap = REUSABLE_WORD_ID_MAP;
  let wordIds = REUSABLE_WORD_IDS;
  let wordLens = REUSABLE_WORD_LENS;
  let wordCapacity = REUSABLE_WORD_IDS.length;
  let nWords = 0;
  const allSentenceLengths = [];
  const blankParagraphLengths = [];
  const lineParagraphLengths = [];

  let nextWordId = 0;
  let complexWordCount = 0;
  let wordLenSum = 0;
  let buzzWordCount = 0;
  let firstPersonCount = 0;
  let contractionCount = 0;

  let currentSentenceWords = 0;
  let currentBlankParaWords = 0;
  let currentLineParaWords = 0;
  let lastWord = '';
  let wordStart = -1;

  for (let i = 0; i <= len; i++) {
    const c = i < len ? normalizedInput.charCodeAt(i) : 32;
    if (c >= 97 && c <= 122) {
      if (wordStart === -1) wordStart = i;
      continue;
    }

    if (wordStart !== -1 && (c === 39 || c === 45)) {
      const next = i + 1 < len ? normalizedInput.charCodeAt(i + 1) : 0;
      if (next >= 97 && next <= 122) {
        continue;
      }
    }

    if (wordStart !== -1) {
      let end = i;
      while (end > wordStart) {
        const cc = normalizedInput.charCodeAt(end - 1);
        if (cc === 39 || cc === 45) end--;
        else break;
      }
      if (end > wordStart) {
        const norm = normalizedInput.slice(wordStart, end);
        lastWord = norm;
        let id = wordIdMap.get(norm);
        if (id === undefined) {
          id = nextWordId++;
          wordIdMap.set(norm, id);
        }

        if (nWords === wordCapacity) {
          const grownIds = new Uint16Array(wordCapacity * 2);
          const grownLens = new Uint16Array(wordCapacity * 2);
          grownIds.set(wordIds);
          grownLens.set(wordLens);
          wordIds = grownIds;
          wordLens = grownLens;
          wordCapacity = grownIds.length;
        }

        const wLen = end - wordStart;
        wordIds[nWords] = id;
        wordLens[nWords] = wLen;
        nWords++;
        wordLenSum += wLen;
        currentSentenceWords++;
        currentBlankParaWords++;
        currentLineParaWords++;

        const flags = getWordFlags(norm, wLen);
        if (flags !== 0) {
          if (flags & 1) complexWordCount++;
          if (flags & 2) buzzWordCount++;
          if (flags & 4) firstPersonCount++;
          if (flags & 8) contractionCount++;
        }
      }
      wordStart = -1;
    }

    if (i === len) break;

    if (c === 10) {
      if (currentSentenceWords > 0) {
        allSentenceLengths.push(currentSentenceWords);
        currentSentenceWords = 0;
      }
      if (currentLineParaWords >= 10) {
        lineParagraphLengths.push(currentLineParaWords);
      }
      currentLineParaWords = 0;

      // Count consecutive newlines (ignoring spaces/tabs between newlines) for blank-line paragraphs
      let nlCount = 1;
      let j = i + 1;
      while (j < len) {
        const nc = normalizedInput.charCodeAt(j);
        if (nc === 10) {
          nlCount++;
          j++;
        } else if (nc === 32 || nc === 9) {
          j++;
        } else {
          break;
        }
      }
      if (nlCount >= 2) {
        if (currentBlankParaWords >= 10) {
          blankParagraphLengths.push(currentBlankParaWords);
        }
        currentBlankParaWords = 0;
      }
      i = j - 1;
    } else if (c === 46 || c === 33 || c === 63) {
      if (currentSentenceWords > 0) {
        const next = i + 1 < len ? normalizedInput.charCodeAt(i + 1) : 32;
        const atBoundary = next <= 32 || next === 34 || next === 41 || next === 93 || next === 8221;
        const isDecimal =
          c === 46 &&
          i > 0 &&
          normalizedInput.charCodeAt(i - 1) >= 48 &&
          normalizedInput.charCodeAt(i - 1) <= 57 &&
          next >= 48 &&
          next <= 57;
        const isAbbrev = c === 46 && (ABBREV_WORDS.has(lastWord) || lastWord.length === 1);
        if (atBoundary && !isDecimal && !isAbbrev) {
          allSentenceLengths.push(currentSentenceWords);
          currentSentenceWords = 0;
        }
      }
    }
  }
  if (currentSentenceWords > 0) allSentenceLengths.push(currentSentenceWords);
  if (currentLineParaWords >= 10) lineParagraphLengths.push(currentLineParaWords);
  if (currentBlankParaWords >= 10) blankParagraphLengths.push(currentBlankParaWords);

  const totalWords = Math.max(1, nWords);

  // 1. Burstiness Inverse: Sentence-length CV + Paragraph-length CV (excluding short headers)
  const proseLengths = [];
  for (let i = 0; i < allSentenceLengths.length; i++) {
    if (allSentenceLengths[i] >= 4) proseLengths.push(allSentenceLengths[i]);
  }
  const lengths = proseLengths.length >= 2 ? proseLengths : allSentenceLengths;

  let meanLen = 0;
  let cvLen = 0.85;
  let sentenceBurstinessScore = 0;
  if (lengths.length >= 2) {
    let sum = 0;
    for (let i = 0; i < lengths.length; i++) sum += lengths[i];
    meanLen = sum / lengths.length;
    let varSum = 0;
    for (let i = 0; i < lengths.length; i++) {
      const d = lengths[i] - meanLen;
      varSum += d * d;
    }
    cvLen = meanLen > 0 ? Math.sqrt(varSum / lengths.length) / meanLen : 0.85;
    sentenceBurstinessScore = mapBurstinessCVToScore(cvLen);
  } else if (lengths.length === 1) {
    meanLen = lengths[0];
    sentenceBurstinessScore = meanLen >= 16 && meanLen <= 22 ? 0.55 : 0.15;
  }

  const activeParaLengths =
    blankParagraphLengths.length >= 2
      ? blankParagraphLengths
      : lineParagraphLengths.length >= 2
      ? lineParagraphLengths
      : [];

  let paraCV = null;
  let burstinessScore = sentenceBurstinessScore;
  if (activeParaLengths.length >= 2) {
    let pSum = 0;
    for (let i = 0; i < activeParaLengths.length; i++) pSum += activeParaLengths[i];
    const pMean = pSum / activeParaLengths.length;
    let pVarSum = 0;
    for (let i = 0; i < activeParaLengths.length; i++) {
      const pd = activeParaLengths[i] - pMean;
      pVarSum += pd * pd;
    }
    paraCV = pMean > 0 ? Math.sqrt(pVarSum / activeParaLengths.length) / pMean : 0.45;
    const paragraphBurstinessScore = mapParagraphBurstinessCVToScore(paraCV);
    burstinessScore = clamp(sentenceBurstinessScore * 0.75 + paragraphBurstinessScore * 0.25, 0, 1);
  }

  // 2. MATTR (50-word sliding window via reusable Uint16Array over dense IDs)
  const mattrWin = 50;
  let mattr = 0;
  if (nWords > 0) {
    if (nWords <= mattrWin) {
      mattr = nextWordId / nWords;
    } else {
      const freq = nextWordId <= MATTR_FREQ_BUF.length ? MATTR_FREQ_BUF : new Uint16Array(nextWordId);
      freq.fill(0, 0, nextWordId);
      let distinct = 0;
      for (let i = 0; i < mattrWin; i++) {
        const id = wordIds[i];
        if (freq[id] === 0) distinct++;
        freq[id]++;
      }
      let sumTTR = distinct / mattrWin;
      const steps = nWords - mattrWin;
      for (let i = 0; i < steps; i++) {
        const outId = wordIds[i];
        freq[outId]--;
        if (freq[outId] === 0) distinct--;
        const inId = wordIds[i + mattrWin];
        if (freq[inId] === 0) distinct++;
        freq[inId]++;
        sumTTR += distinct / mattrWin;
      }
      mattr = sumTTR / (steps + 1);
    }
  }
  const mattrScore = nWords > 0 ? mapMATTRToScore(mattr) : 0;

  // 3. 3-Gram Repetition Density (open-addressed Int32Array hash table, zero GC)
  let extraTrigramRepeats = 0;
  const totalTrigrams = Math.max(0, nWords - 2);
  if (totalTrigrams > 0) {
    if (nextWordId < 512 && totalTrigrams < 512) {
      trigramGeneration++;
      if (trigramGeneration >= 0xffffffff) {
        REUSABLE_TG_GEN.fill(0);
        trigramGeneration = 1;
      }
      const gen = trigramGeneration;
      for (let i = 0; i < totalTrigrams; i++) {
        const key = (wordIds[i] << 18) | (wordIds[i + 1] << 9) | wordIds[i + 2];
        let slot = (Math.imul(key, 2654435761) >>> 22) & TG_TABLE_MASK;
        while (REUSABLE_TG_GEN[slot] === gen) {
          if (REUSABLE_TG_KEYS[slot] === key) {
            extraTrigramRepeats++;
            slot = -1;
            break;
          }
          slot = (slot + 1) & TG_TABLE_MASK;
        }
        if (slot !== -1) {
          REUSABLE_TG_GEN[slot] = gen;
          REUSABLE_TG_KEYS[slot] = key;
        }
      }
    } else {
      const seenTrigrams = new Set();
      for (let i = 0; i < totalTrigrams; i++) {
        const key = `${wordIds[i]}_${wordIds[i + 1]}_${wordIds[i + 2]}`;
        if (seenTrigrams.has(key)) extraTrigramRepeats++;
        else seenTrigrams.add(key);
      }
    }
  }
  const repeatsPer100 = (extraTrigramRepeats / totalWords) * 100;
  const ngramScore = mapTrigramScore(extraTrigramRepeats, totalWords);

  // 4. Syllable Complexity Uniformity (>=3 syllables + low word-length variance)
  const complexRatio = complexWordCount / totalWords;
  const meanWordLen = wordLenSum / totalWords;
  let wordLenVar = 0;
  for (let i = 0; i < nWords; i++) {
    const diff = wordLens[i] - meanWordLen;
    wordLenVar += diff * diff;
  }
  const wordLenCV =
    meanWordLen > 0 ? Math.sqrt(wordLenVar / totalWords) / meanWordLen : 0.6;
  const complexComp = clamp((complexRatio - 0.08) / 0.22, 0, 1);
  const wordLenUniformComp = clamp((0.55 - wordLenCV) / 0.25, 0, 1);
  const syllableScore = clamp(complexComp * 0.72 + wordLenUniformComp * 0.28, 0, 1);

  // 5. Typographic Signature (ignores . : ; and math symbols; em/en-dash = 1.5x weight)
  const complexPunct = analyzeComplexPunctuation(windowText);
  const punctWeightedPer100 = (complexPunct.weightedCount / totalWords) * 100;
  const punctuationScore = clamp(punctWeightedPer100 / 2.5, 0, 1);

  // 6. Multi-LLM Cliche Lexicon (case-insensitive single words + stock phrases per 100 words)
  const phraseCount = countLiteralPhrasesFast(normalizedInput);
  const clicheWeighted = buzzWordCount + phraseCount * 1.25;
  const clichePer100 = (clicheWeighted / totalWords) * 100;
  const buzzwordScore = mapClicheScore(clichePer100);

  // 7. Syntactic Parallelism & Rule of Three (zero-allocation charCodeAt scanner)
  let syntaxMatchCount = 0;
  let idx = normalizedInput.indexOf('not only');
  while (idx !== -1) {
    const limit = Math.min(len, idx + 120);
    let stop = limit;
    for (let k = idx + 8; k < limit; k++) {
      const ch = normalizedInput.charCodeAt(k);
      if (ch === 46 || ch === 33 || ch === 63 || ch === 59) {
        stop = k;
        break;
      }
    }
    const butIdx = normalizedInput.indexOf('but also', idx + 8);
    if (butIdx !== -1 && butIdx < stop) syntaxMatchCount++;
    idx = normalizedInput.indexOf('not only', idx + 8);
  }

  idx = normalizedInput.indexOf('whether');
  while (idx !== -1) {
    const limit = Math.min(len, idx + 120);
    let stop = limit;
    for (let k = idx + 7; k < limit; k++) {
      const ch = normalizedInput.charCodeAt(k);
      if (ch === 46 || ch === 33 || ch === 63 || ch === 59 || ch === 44) {
        stop = k;
        break;
      }
    }
    const orIdx = normalizedInput.indexOf(' or ', idx + 7);
    if (orIdx !== -1 && orIdx < stop) syntaxMatchCount++;
    idx = normalizedInput.indexOf('whether', idx + 7);
  }

  idx = normalizedInput.indexOf(', and ');
  while (idx !== -1) {
    // Check >= 3 lowercase letters immediately after ", and "
    let a = idx + 6;
    let afterLetters = 0;
    while (a < len && afterLetters < 3) {
      const ch = normalizedInput.charCodeAt(a);
      if (ch >= 97 && ch <= 122) {
        afterLetters++;
        a++;
      } else {
        break;
      }
    }
    if (afterLetters === 3) {
      // Scan backwards before ", and " for "word1, word2" (>=3 letters each)
      let p = idx - 1;
      let w2Letters = 0;
      while (p >= 0) {
        const ch = normalizedInput.charCodeAt(p);
        if ((ch >= 97 && ch <= 122) || ch === 45) {
          if (ch !== 45) w2Letters++;
          p--;
        } else {
          break;
        }
      }
      if (w2Letters >= 3) {
        while (p >= 0 && (normalizedInput.charCodeAt(p) === 32 || normalizedInput.charCodeAt(p) === 9)) p--;
        if (p >= 0 && normalizedInput.charCodeAt(p) === 44) {
          p--;
          let w1Letters = 0;
          while (p >= 0) {
            const ch = normalizedInput.charCodeAt(p);
            if ((ch >= 97 && ch <= 122) || ch === 45) {
              if (ch !== 45) w1Letters++;
              p--;
            } else {
              break;
            }
          }
          if (w1Letters >= 3) {
            syntaxMatchCount++;
          }
        }
      }
    }
    idx = normalizedInput.indexOf(', and ', idx + 6);
  }

  idx = normalizedInput.indexOf('from ');
  while (idx !== -1) {
    const prev = idx > 0 ? normalizedInput.charCodeAt(idx - 1) : 32;
    if (!(prev >= 97 && prev <= 122)) {
      const limit = Math.min(len, idx + 48);
      const toIdx = normalizedInput.indexOf(' to ', idx + 7);
      if (toIdx !== -1 && toIdx + 6 <= limit) {
        let valid = true;
        let spaces = 0;
        for (let k = idx + 5; k < toIdx; k++) {
          const ch = normalizedInput.charCodeAt(k);
          if (ch === 32) {
            spaces++;
            if (spaces > 2) { valid = false; break; }
          } else if (!((ch >= 97 && ch <= 122) || ch === 45)) {
            valid = false;
            break;
          }
        }
        if (valid) {
          let afterLetters = 0;
          for (let k = toIdx + 4; k < Math.min(len, toIdx + 7); k++) {
            const ch = normalizedInput.charCodeAt(k);
            if (ch >= 97 && ch <= 122) afterLetters++;
            else break;
          }
          if (afterLetters >= 2) syntaxMatchCount++;
        }
      }
    }
    idx = normalizedInput.indexOf('from ', idx + 5);
  }

  const syntaxPer100 = (syntaxMatchCount / totalWords) * 100;
  const syntaxScore = clamp(syntaxPer100 / 2.0, 0, 1);

  // 8. Impersonal Tone & Contraction Deficit (first-person pronouns carry 1.8x stronger human weight)
  const personalPer100 = ((firstPersonCount * 1.8 + contractionCount * 1.0) / totalWords) * 100;
  const impersonalScore = clamp(1 - personalPer100 / 6.5, 0, 1);

  return {
    scores: {
      uniformity: burstinessScore,
      lexicalDiversity: mattrScore,
      ngramRepetition: ngramScore,
      syllableComplexity: syllableScore,
      punctuationSignature: punctuationScore,
      buzzwordDensity: buzzwordScore,
      syntacticParallelism: syntaxScore,
      impersonalTone: impersonalScore,
    },
    telemetry: {
      charCount: windowText.length,
      wordCount: nWords,
      sentenceCount: allSentenceLengths.length,
      cvLen,
      paraCV,
      meanLen,
      mattr,
      repeatsPer100,
      extraTrigramRepeats,
      complexRatio,
      wordLenCV,
      emDashCount: complexPunct.dashCount,
      otherComplexPunctCount: complexPunct.otherComplexCount,
      buzzWordCount,
      phraseCount,
      clichePer100,
      syntaxMatchCount,
      contractionCount,
      firstPersonCount,
    },
  };
}

/**
 * Extract a bounded ~250-word window starting cleanly at a whitespace boundary
 * around `anchorOffset` in O(1) time without scanning the entire document.
 */
function sliceBoundedWindowAt(text, anchorOffset, targetWords = WINDOW_WORDS) {
  const len = text.length;
  const probeSize = Math.max(2000, targetWords * 8);
  let start = clamp(anchorOffset, 0, Math.max(0, len - 1));

  if (start > 0 && text.charCodeAt(start - 1) > 32) {
    const nextSpace = text.indexOf(' ', start);
    if (nextSpace !== -1 && nextSpace - start < 40) {
      start = nextSpace + 1;
    }
  }

  const end = Math.min(len, start + probeSize);
  let inToken = false;
  let count = 0;
  let cutPos = end;

  for (let i = start; i < end; i++) {
    const c = text.charCodeAt(i);
    if (c > 32) {
      if (!inToken) {
        inToken = true;
        count++;
      }
    } else {
      if (inToken && count >= targetWords) {
        cutPos = i;
        break;
      }
      inToken = false;
    }
  }

  return text.slice(start, cutPos);
}

/**
 * Adaptive Multi-Scale Window Extractor:
 * - <= 300 words: 1 window (full text)
 * - 301 .. 25,000 words: sliding 250-word windows (step 125 words)
 * - > 25,000 words (up to 100M+ chars): O(1) Stratified Reservoir Sampling of 100 evenly
 *   distributed 250-word windows across beginning, middle, and end.
 */
export function buildAdaptiveWindows(text) {
  const safeText = sanitizeTextForAnalysis(text);
  const charCount = safeText.length;

  // Fast O(1) path for massive texts (>160k chars, including 100M+ chars)
  if (charCount > MASSIVE_CHAR_THRESHOLD) {
    const windows = [];
    const maxAnchor = Math.max(0, charCount - 2600);
    for (let k = 0; k < RESERVOIR_WINDOW_COUNT; k++) {
      const ratio = RESERVOIR_WINDOW_COUNT === 1 ? 0 : k / (RESERVOIR_WINDOW_COUNT - 1);
      const anchor = Math.floor(ratio * maxAnchor);
      const slice = sliceBoundedWindowAt(safeText, anchor, WINDOW_WORDS);
      if (slice.trim().length > 0) {
        windows.push(slice);
      }
    }
    return {
      strategy: 'stratified-reservoir',
      strategyLabel: `Stratified Reservoir Sampling (${windows.length} × ${WINDOW_WORDS}-word windows)`,
      windows,
      exactWords: null,
      exactSentences: null,
    };
  }

  // Exact word tokenization for <= 160k chars
  const words = extractWords(safeText);
  const wordCount = words.length;

  if (wordCount <= SINGLE_WINDOW_MAX_WORDS) {
    return {
      strategy: 'single-window',
      strategyLabel: `Single Window (${wordCount} words)`,
      windows: [safeText],
      exactWords: words,
      exactSentences: segmentSentences(safeText),
    };
  }

  if (wordCount <= SLIDING_MAX_WORDS) {
    const windows = [];
    for (let startIdx = 0; startIdx < wordCount; startIdx += SLIDING_STEP_WORDS) {
      const endIdx = Math.min(wordCount - 1, startIdx + WINDOW_WORDS - 1);
      const charStart = words[startIdx].start;
      let charEnd = words[endIdx].end;
      if (charEnd < safeText.length && /[.!?;,]/.test(safeText[charEnd])) {
        charEnd++;
      }
      windows.push(safeText.slice(charStart, charEnd));
      if (endIdx === wordCount - 1) {
        break;
      }
    }
    return {
      strategy: 'sliding-window',
      strategyLabel: `Sliding Windows (${windows.length} × ${WINDOW_WORDS}w, step ${SLIDING_STEP_WORDS}w · Median)`,
      windows,
      exactWords: words,
      exactSentences: segmentSentences(safeText),
    };
  }

  // > 25,000 words but <= 160k chars: Stratified Reservoir Sampling over word indices
  const windows = [];
  const maxStart = Math.max(0, wordCount - WINDOW_WORDS);
  for (let k = 0; k < RESERVOIR_WINDOW_COUNT; k++) {
    const startIdx = Math.floor((k / (RESERVOIR_WINDOW_COUNT - 1)) * maxStart);
    const endIdx = Math.min(wordCount - 1, startIdx + WINDOW_WORDS - 1);
    const charStart = words[startIdx].start;
    let charEnd = words[endIdx].end;
    if (charEnd < safeText.length && /[.!?;,]/.test(safeText[charEnd])) {
      charEnd++;
    }
    windows.push(safeText.slice(charStart, charEnd));
  }

  return {
    strategy: 'stratified-reservoir',
    strategyLabel: `Stratified Reservoir Sampling (${windows.length} × ${WINDOW_WORDS}-word windows)`,
    windows,
    exactWords: words,
    exactSentences: segmentSentences(safeText),
  };
}

/**
 * Determine gauge stroke color for a 0-100 score.
 */
export function getGaugeColor(score, theme = 'dark') {
  const rounded = Math.round(clamp(score, 0, 100));
  if (rounded <= 20) {
    return theme === 'light' ? '#16A34A' : '#22C55E';
  }
  if (rounded <= 50) {
    return '#FACC15';
  }
  if (rounded <= 75) {
    return '#F97316';
  }
  return '#EF4444';
}

export function getVerdict(score) {
  const rounded = Math.round(clamp(score, 0, 100));
  if (rounded <= 20) {
    return {
      band: 'low',
      label: 'Likely Human',
      explanation:
        'Strong sentence and paragraph burstiness, natural diction, and personal markers indicate predominantly human authorship.',
    };
  }
  if (rounded <= 50) {
    return {
      band: 'mid',
      label: 'Mixed / Low AI Signal',
      explanation:
        'Text exhibits moderate structural regularity or polished phrasing alongside organic human variation. Could be edited or formal human prose.',
    };
  }
  if (rounded <= 75) {
    return {
      band: 'high',
      label: 'Moderate-High AI Signal',
      explanation:
        'Multiple length-invariant stylometric indicators align with generative models across sampled windows.',
    };
  }
  return {
    band: 'critical',
    label: 'High AI Probability',
    explanation:
      'Strong Logistic Regression convergence across sentence/paragraph uniformity, syntactic parallelism, syllable consistency, and impersonal tone.',
  };
}

/**
 * O(1)-bounded live stats for arbitrarily large texts (up to 100M+ chars).
 */
export function computeTextStats(text) {
  const safeText = sanitizeTextForAnalysis(text);
  const characters = safeText.length;

  let wordCount = 0;
  let sentenceCount = 0;
  let isEstimated = false;

  if (characters === 0) {
    return {
      characters: 0,
      wordCount: 0,
      sentenceCount: 0,
      readingSeconds: 0,
      readingTimeLabel: '0 sec',
      isEstimated: false,
    };
  }

  if (characters <= MASSIVE_CHAR_THRESHOLD) {
    const words = extractWords(safeText);
    const sentences = segmentSentences(safeText);
    wordCount = words.length;
    sentenceCount = sentences.length;
  } else {
    // Fast O(1) density estimation over 20 stratified 2KB probes
    isEstimated = true;
    const probeCount = 20;
    const probeLen = 2000;
    let sampledChars = 0;
    let sampledWords = 0;
    let sampledSentences = 0;
    const maxStart = Math.max(0, characters - probeLen);

    for (let i = 0; i < probeCount; i++) {
      const pos = Math.floor((i / (probeCount - 1)) * maxStart);
      const chunk = safeText.slice(pos, pos + probeLen);
      sampledChars += chunk.length;
      sampledWords += extractWords(chunk).length;
      sampledSentences += segmentSentences(chunk).length;
    }

    wordCount = Math.round((sampledWords / Math.max(1, sampledChars)) * characters);
    sentenceCount = Math.max(
      1,
      Math.round((sampledSentences / Math.max(1, sampledChars)) * characters)
    );
  }

  const readingSeconds = wordCount === 0 ? 0 : Math.max(1, Math.round((wordCount / 225) * 60));
  let readingTimeLabel = '0 sec';
  if (readingSeconds > 0 && readingSeconds < 60) {
    readingTimeLabel = `${readingSeconds} sec`;
  } else if (readingSeconds >= 60 && readingSeconds < 3600) {
    readingTimeLabel = `${Math.ceil(readingSeconds / 60)} min`;
  } else if (readingSeconds >= 3600) {
    const hours = (readingSeconds / 3600).toFixed(1);
    readingTimeLabel = `${hours} hr`;
  }

  return {
    characters,
    wordCount,
    sentenceCount,
    readingSeconds,
    readingTimeLabel,
    isEstimated,
  };
}

function deduplicateSpans(spans) {
  const sorted = [...spans].sort(
    (a, b) => a.start - b.start || b.end - b.start - (a.end - a.start)
  );
  const result = [];
  let lastEnd = -1;
  for (const s of sorted) {
    if (s.start >= lastEnd) {
      result.push(s);
      lastEnd = s.end;
    }
  }
  return result;
}

/**
 * Resolve overlaps across inline highlight categories so every character in the
 * annotated text appears exactly once without duplication or broken tags.
 */
export function buildNonOverlappingInlineSpans({
  buzzwordMatches,
  syntaxMatches,
  punctuationMatches,
  repeatedTrigrams,
}) {
  const candidates = [];

  for (const p of punctuationMatches) {
    candidates.push({
      type: 'punctuation',
      priority: 4,
      start: p.start,
      end: p.end,
      badge: '[Punctuation/Dash]',
      tooltip: p.reason,
    });
  }

  for (const b of buzzwordMatches) {
    candidates.push({
      type: 'buzzword',
      priority: 3,
      start: b.start,
      end: b.end,
      badge: '[LLM Buzzword]',
      tooltip: b.tooltip || `Overrepresented Multi-LLM vocabulary: "${b.word}"`,
    });
  }

  for (const tg of repeatedTrigrams) {
    for (const occ of tg.occurrences) {
      candidates.push({
        type: 'trigram',
        priority: 2,
        start: occ.start,
        end: occ.end,
        badge: '[Repeated 3-Gram]',
        tooltip: `Repeated 3-word phrase (${tg.count}x in passage): "${tg.key}"`,
      });
    }
  }

  for (const syn of syntaxMatches) {
    candidates.push({
      type: 'syntax',
      priority: 1,
      start: syn.start,
      end: syn.end,
      badge: '[Syntax Pattern]',
      tooltip: `Rhetorical LLM structure — ${syn.label}`,
    });
  }

  candidates.sort((a, b) => b.priority - a.priority || a.start - b.start);

  const accepted = [];
  for (const cand of candidates) {
    const overlaps = accepted.some(
      (existing) => cand.start < existing.end && cand.end > existing.start
    );
    if (!overlaps) {
      accepted.push(cand);
    }
  }

  accepted.sort((a, b) => a.start - b.start);
  return accepted;
}

/**
 * Build interactive highlighter annotations on bounded text (full text up to 24k chars,
 * or stratified beginning/middle/end excerpt for massive texts so the DOM never freezes).
 */
function buildAnnotationPayload(sourceText, adaptiveResult) {
  let annotatedText = sourceText;
  let isExcerpt = false;

  if (sourceText.length > ANNOTATED_MAX_CHARS) {
    isExcerpt = true;
    const w = adaptiveResult.windows;
    const trimPreview = (s) => (s && s.length > 950 ? s.slice(0, s.lastIndexOf(' ', 950) || 950) : s || '');
    const first = trimPreview(w[0] || sourceText.slice(0, 950));
    const mid = trimPreview(w[Math.floor(w.length / 2)]);
    const last = trimPreview(w[w.length - 1]);
    const parts = [first];
    if (mid && mid !== first) parts.push(mid);
    if (last && last !== mid && last !== first) parts.push(last);
    annotatedText = parts.join('\n\n[ ... sampled strata omitted for instant rendering ... ]\n\n');
  }

  const words = extractWords(annotatedText);
  const sentences = segmentSentences(annotatedText);
  const proseSentences = sentences.filter((s) => s.words.length >= 4);
  const activeSentences = proseSentences.length >= 2 ? proseSentences : sentences;
  const meanLen =
    activeSentences.length > 0
      ? activeSentences.reduce((acc, s) => acc + s.words.length, 0) / activeSentences.length
      : 0;
  const variance =
    activeSentences.length > 0
      ? activeSentences.reduce((acc, s) => acc + Math.pow(s.words.length - meanLen, 2), 0) /
        activeSentences.length
      : 0;
  const cvLen = meanLen > 0 ? Math.sqrt(variance) / meanLen : 0.85;

  const uniformSentences = activeSentences.filter((s) => {
    const wc = s.words.length;
    return wc >= 16 && wc <= 22 && (Math.abs(wc - meanLen) <= 4.5 || cvLen <= 0.35);
  });

  // Complex punctuation matches (ignores . : ; and math symbols; em/en-dash weighted 1.5x)
  const punctuationMatches = [];
  RE_EM_DASH.lastIndex = 0;
  let m;
  while ((m = RE_EM_DASH.exec(annotatedText)) !== null) {
    punctuationMatches.push({
      start: m.index,
      end: m.index + m[0].length,
      text: m[0],
      reason: 'Em/en-dash typographic signature (1.5x complex punctuation weight).',
    });
  }
  RE_ELLIPSIS.lastIndex = 0;
  while ((m = RE_ELLIPSIS.exec(annotatedText)) !== null) {
    punctuationMatches.push({
      start: m.index,
      end: m.index + m[0].length,
      text: m[0],
      reason: 'Ellipsis typographic pause signature (1.0x complex punctuation weight).',
    });
  }
  RE_PROSE_PARENS.lastIndex = 0;
  while ((m = RE_PROSE_PARENS.exec(annotatedText)) !== null) {
    punctuationMatches.push({
      start: m.index,
      end: m.index + m[0].length,
      text: m[0],
      reason: 'Parenthetical clause marker (1.0x complex punctuation weight).',
    });
  }

  // Multi-LLM buzzword single-word & stock-phrase matches
  const buzzwordMatches = [];
  LLM_CLICHE_PHRASE_REGEX.lastIndex = 0;
  while ((m = LLM_CLICHE_PHRASE_REGEX.exec(annotatedText)) !== null) {
    buzzwordMatches.push({
      start: m.index,
      end: m.index + m[0].length,
      word: m[0],
      tooltip: `Multi-LLM stock phrase: "${m[0]}"`,
    });
  }
  for (const w of words) {
    if (LLM_BUZZWORDS.has(w.normalized)) {
      buzzwordMatches.push({
        start: w.start,
        end: w.end,
        word: w.raw,
        tooltip: `Overrepresented Multi-LLM vocabulary: "${w.raw}"`,
      });
    }
  }
  const dedupedBuzzwords = deduplicateSpans(buzzwordMatches);

  // Syntactic parallelism & Rule of Three matches
  const syntaxMatches = [];
  for (const pat of SYNTAX_PATTERNS) {
    pat.regex.lastIndex = 0;
    while ((m = pat.regex.exec(annotatedText)) !== null) {
      syntaxMatches.push({
        start: m.index,
        end: m.index + m[0].length,
        text: m[0],
        label: pat.label,
      });
    }
  }
  const dedupedSyntax = deduplicateSpans(syntaxMatches);

  // Repeated 3-grams
  const trigramMap = new Map();
  for (let i = 0; i < words.length - 2; i++) {
    const key = `${words[i].normalized} ${words[i + 1].normalized} ${words[i + 2].normalized}`;
    if (!trigramMap.has(key)) {
      trigramMap.set(key, []);
    }
    trigramMap.get(key).push({
      start: words[i].start,
      end: words[i + 2].end,
      phrase: annotatedText.slice(words[i].start, words[i + 2].end),
    });
  }
  const repeatedTrigrams = [];
  for (const [key, occurrences] of trigramMap.entries()) {
    if (occurrences.length >= 2) {
      repeatedTrigrams.push({ key, count: occurrences.length, occurrences });
    }
  }

  const inlineSpans = buildNonOverlappingInlineSpans({
    buzzwordMatches: dedupedBuzzwords,
    syntaxMatches: dedupedSyntax,
    punctuationMatches,
    repeatedTrigrams,
  });

  return {
    annotatedText,
    isExcerpt,
    sentences,
    uniformSentenceSet: new Set(uniformSentences.map((s) => s.start)),
    meanSentenceLength: meanLen,
    inlineSpans,
    highlightCounts: {
      buzzword: inlineSpans.filter((s) => s.type === 'buzzword').length,
      syntax: inlineSpans.filter((s) => s.type === 'syntax').length,
      punctuation: inlineSpans.filter((s) => s.type === 'punctuation').length,
      sentence: uniformSentences.length,
      trigram: inlineSpans.filter((s) => s.type === 'trigram').length,
    },
    details: {
      buzzwords: dedupedBuzzwords.map((b) => b.word),
      syntaxPatterns: dedupedSyntax.map((s) => `${s.label}: "${s.text}"`),
      repeatedTrigrams: repeatedTrigrams.map((t) => `"${t.key}" (${t.count}x)`),
      emDashCount: punctuationMatches.filter((p) => p.text === '—' || p.text === '–' || p.text === '--').length,
      otherComplexPunctCount: punctuationMatches.filter((p) => p.text !== '—' && p.text !== '–' && p.text !== '--').length,
    },
  };
}

/**
 * Master Scale-Invariant Multi-Window Analyzer (AI Text Detector Version 3.2).
 */
export function analyzeText(text) {
  const safeText = sanitizeTextForAnalysis(text);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const adaptive = buildAdaptiveWindows(safeText);

  const windowResults = adaptive.windows.map((wText) => analyzeWindow(wText));
  const windowCount = Math.max(1, windowResults.length);

  // Reuse already-computed window telemetry for massive docs instead of a second probe pass
  let stats;
  if (safeText.length > MASSIVE_CHAR_THRESHOLD) {
    let sampledChars = 0;
    let sampledWords = 0;
    let sampledSentences = 0;
    for (let i = 0; i < windowResults.length; i++) {
      sampledChars += windowResults[i].telemetry.charCount;
      sampledWords += windowResults[i].telemetry.wordCount;
      sampledSentences += windowResults[i].telemetry.sentenceCount;
    }
    const wordCount = Math.round((sampledWords / Math.max(1, sampledChars)) * safeText.length);
    const sentenceCount = Math.max(
      1,
      Math.round((sampledSentences / Math.max(1, sampledChars)) * safeText.length)
    );
    const readingSeconds = wordCount === 0 ? 0 : Math.max(1, Math.round((wordCount / 225) * 60));
    const readingTimeLabel =
      readingSeconds >= 3600
        ? `${(readingSeconds / 3600).toFixed(1)} hr`
        : readingSeconds >= 60
        ? `${Math.ceil(readingSeconds / 60)} min`
        : `${readingSeconds} sec`;
    stats = {
      characters: safeText.length,
      wordCount,
      sentenceCount,
      readingSeconds,
      readingTimeLabel,
      isEstimated: true,
    };
  } else {
    stats = computeTextStats(safeText);
  }

  // Aggregate each metric via Median across all windows (scale-invariant)
  const metricIds = METRIC_DEFINITIONS.map((m) => m.id);
  const medianNormalizedScores = {};

  for (const id of metricIds) {
    const vals = windowResults.map((wr) => wr.scores[id]);
    medianNormalizedScores[id] = clamp(computeMedian(vals), 0, 1);
  }

  // Median telemetry for crisp per-card display
  const medCV = computeMedian(windowResults.map((w) => w.telemetry.cvLen));
  const paraCVs = windowResults
    .map((w) => w.telemetry.paraCV)
    .filter((v) => v !== null && Number.isFinite(v));
  const medParaCV = paraCVs.length > 0 ? computeMedian(paraCVs) : null;
  const medMeanLen = computeMedian(windowResults.map((w) => w.telemetry.meanLen));
  const medMATTR = computeMedian(windowResults.map((w) => w.telemetry.mattr));
  const medRepeatsPer100 = computeMedian(windowResults.map((w) => w.telemetry.repeatsPer100));
  const medComplexRatio = computeMedian(windowResults.map((w) => w.telemetry.complexRatio));
  const medWordLenCV = computeMedian(windowResults.map((w) => w.telemetry.wordLenCV));
  const medEmDash = Math.round(computeMedian(windowResults.map((w) => w.telemetry.emDashCount)));
  const medOtherComplex = Math.round(
    computeMedian(windowResults.map((w) => w.telemetry.otherComplexPunctCount))
  );
  const medClichePer100 = computeMedian(windowResults.map((w) => w.telemetry.clichePer100));
  const medSyntaxCount = Math.round(
    computeMedian(windowResults.map((w) => w.telemetry.syntaxMatchCount))
  );
  const medContractions = Math.round(
    computeMedian(windowResults.map((w) => w.telemetry.contractionCount))
  );
  const medFirstPerson = Math.round(
    computeMedian(windowResults.map((w) => w.telemetry.firstPersonCount))
  );

  const rawSummaries = {
    uniformity:
      medParaCV !== null
        ? `Sent CV ${medCV.toFixed(2)} · Para CV ${medParaCV.toFixed(2)} · Avg ${medMeanLen.toFixed(1)} w`
        : `Sent CV ${medCV.toFixed(2)} · Avg ${medMeanLen.toFixed(1)} w/sent`,
    lexicalDiversity: `MATTR-50 ${medMATTR.toFixed(2)} (LLM band 0.72-0.78)`,
    ngramRepetition: `${medRepeatsPer100.toFixed(1)} repeats / 100w`,
    syllableComplexity: `${Math.round(medComplexRatio * 100)}% >=3 syl · len CV ${medWordLenCV.toFixed(2)}`,
    punctuationSignature: `${medEmDash} dash (1.5x) · ${medOtherComplex} other / win`,
    buzzwordDensity: `${medClichePer100.toFixed(1)} weighted cliches / 100w`,
    syntacticParallelism: `${medSyntaxCount} pattern${medSyntaxCount === 1 ? '' : 's'} / window`,
    impersonalTone: `${medFirstPerson} 1st-person (1.8x) · ${medContractions} contr`,
  };

  const metricResults = METRIC_DEFINITIONS.map((def) => {
    const normalized = medianNormalizedScores[def.id];
    return {
      ...def,
      normalizedScore: normalized,
      score: round1(normalized * 100),
      rawSummary: rawSummaries[def.id],
    };
  });

  // Version 3.2 Calibrated Logistic Regression + Sigmoid: P_AI = 1 / (1 + Math.exp(-z))
  const { z: logitZ, probability: overallNormalized } = computeLogisticProbability(
    metricResults.map((m) => m.normalizedScore)
  );
  const overallScore = round1(overallNormalized * 100);
  const verdict = getVerdict(overallScore);

  const annotationPayload = buildAnnotationPayload(safeText, adaptive);
  const elapsedMs = round1(
    (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0
  );

  return {
    overallScore,
    overallNormalized,
    logitZ,
    verdict,
    stats,
    sampling: {
      strategy: adaptive.strategy,
      strategyLabel: adaptive.strategyLabel,
      windowCount,
      elapsedMs,
    },
    metrics: metricResults,
    ...annotationPayload,
  };
}

/**
 * Generate a formatted plain-text scientific stylometric report (.txt export).
 */
export function buildScientificReport(analysis, sourceText) {
  const isoTime = new Date().toISOString();
  const lines = [
    '========================================================================',
    'AI TEXT DETECTOR (VERSION 3.2) — STYLOMETRIC AND STATISTICAL DETECTION',
    'Stylometric and Statistical Detection of Artificial Intelligence-Generated Texts (Offline)',
    '========================================================================',
    '',
    `Generated (UTC):        ${isoTime}`,
    `Overall AI Probability: ${analysis.overallScore.toFixed(1)}% (${analysis.verdict.label})`,
    `Aggregation Model:      Logistic Regression + Sigmoid (z = ${analysis.logitZ.toFixed(4)})`,
    `Formula:                P_AI = 1 / (1 + exp(-z))`,
    `Sampling Strategy:      ${analysis.sampling.strategyLabel}`,
    `Execution Time:         ${analysis.sampling.elapsedMs} ms`,
    '',
    'DOCUMENT STATISTICS',
    '------------------------------------------------------------------------',
    `Characters:             ${analysis.stats.characters.toLocaleString()}`,
    `Words:                  ${analysis.stats.isEstimated ? '~' : ''}${analysis.stats.wordCount.toLocaleString()}`,
    `Sentences:              ${analysis.stats.isEstimated ? '~' : ''}${analysis.stats.sentenceCount.toLocaleString()}`,
    `Est. Reading Time:      ${analysis.stats.readingTimeLabel}`,
    '',
    '8-METRIC LENGTH-INVARIANT BREAKDOWN (MEDIAN ACROSS WINDOWS)',
    '------------------------------------------------------------------------',
  ];

  for (const m of analysis.metrics) {
    const contrib = (m.weight * m.normalizedScore).toFixed(4);
    lines.push(
      `${m.name.padEnd(34)} ${String(m.score.toFixed(1) + '%').padStart(7)}  (${m.weightLabel}, β*S = ${contrib})`
    );
    lines.push(`    Detail: ${m.rawSummary}`);
  }

  lines.push('');
  lines.push('DETECTED PATTERN SUMMARY (ANNOTATED SCOPE)');
  lines.push('------------------------------------------------------------------------');
  lines.push(`Multi-LLM Cliches (${analysis.details.buzzwords.length}): ${analysis.details.buzzwords.slice(0, 40).join(', ') || 'None'}`);
  lines.push(`Syntactic Patterns (${analysis.details.syntaxPatterns.length}): ${analysis.details.syntaxPatterns.slice(0, 20).join(' | ') || 'None'}`);
  lines.push(`Repeated 3-Grams (${analysis.details.repeatedTrigrams.length}): ${analysis.details.repeatedTrigrams.slice(0, 25).join(', ') || 'None'}`);
  lines.push(`Uniform Sentences (16-22w): ${analysis.highlightCounts.sentence}`);
  lines.push(
    `Complex Punctuation Markers: ${analysis.details.emDashCount} em/en-dash(es) [1.5x], ${analysis.details.otherComplexPunctCount} other complex mark(s) [standard . : ; & math ignored]`
  );
  lines.push('');
  lines.push('ANALYZED TEXT EXCERPT');
  lines.push('------------------------------------------------------------------------');
  lines.push(
    sourceText.length > 6000
      ? `${sourceText.slice(0, 6000).trim()}\n\n[... truncated in plain-text export (${sourceText.length.toLocaleString()} chars total) ...]`
      : sourceText.trim()
  );
  lines.push('');
  lines.push('ACADEMIC DISCLAIMER');
  lines.push('------------------------------------------------------------------------');
  lines.push(
    'This report presents probabilistic stylometric indicators computed locally ' +
      'from length-invariant window distributions. It is intended for educational ' +
      'and research analysis only and does not constitute definitive proof of authorship.'
  );

  return lines.join('\n');
}

/**
 * Generate a concise plain-text summary for clipboard copy.
 */
export function buildSummaryText(analysis) {
  const metricLines = analysis.metrics
    .map((m) => `- ${m.name} (${m.weightLabel}): ${Math.round(m.score)}%`)
    .join('\n');

  return [
    `AI Text Detector (Version 3.2) — Stylometric Summary`,
    `Overall AI Probability: ${Math.round(analysis.overallScore)}% (${analysis.verdict.label})`,
    `Model: Logistic Regression + Sigmoid (z = ${analysis.logitZ.toFixed(3)}) · ${analysis.sampling.strategyLabel}`,
    `Stats: ${analysis.stats.isEstimated ? '~' : ''}${analysis.stats.wordCount.toLocaleString()} words · ${analysis.stats.isEstimated ? '~' : ''}${analysis.stats.sentenceCount.toLocaleString()} sentences · ${analysis.stats.characters.toLocaleString()} chars`,
    '',
    '8-Metric Median Breakdown:',
    metricLines,
  ].join('\n');
}

/* ==========================================================================
   Browser DOM Controller (Guarded so Node.js unit tests import cleanly)
   ========================================================================== */
if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    const inputEl = document.getElementById('text-input');
    if (!inputEl) return;

    const analyzeBtn = document.getElementById('analyze-btn');
    const loadAiBtn = document.getElementById('load-ai-sample');
    const loadHumanBtn = document.getElementById('load-human-sample');
    const clearBtn = document.getElementById('clear-btn');
    const exportBtn = document.getElementById('export-report-btn');
    const copyBtn = document.getElementById('copy-summary-btn');
    const copyFeedback = document.getElementById('copy-feedback');
    const validationAlert = document.getElementById('validation-alert');

    const statChars = document.getElementById('stat-chars');
    const statWords = document.getElementById('stat-words');
    const statSentences = document.getElementById('stat-sentences');
    const statReading = document.getElementById('stat-reading');

    const mainGaugeProgress = document.getElementById('main-gauge-progress');
    const mainGaugeValue = document.getElementById('main-gauge-value');
    const verdictLabel = document.getElementById('verdict-label');
    const verdictExplanation = document.getElementById('verdict-explanation');
    const samplingMeta = document.getElementById('sampling-meta');
    const metricsGrid = document.getElementById('metrics-grid');
    const annotatedOutput = document.getElementById('annotated-output');
    const legendBar = document.getElementById('legend-bar');
    const tooltipEl = document.getElementById('hl-tooltip');

    const MAIN_RADIUS = 80;
    const MAIN_CIRCUMFERENCE = 2 * Math.PI * MAIN_RADIUS;
    const MINI_RADIUS = 24;
    const MINI_CIRCUMFERENCE = 2 * Math.PI * MINI_RADIUS;

    let currentAnalysis = null;
    let currentSourceText = '';
    let activeAnimations = new Map();

    if (mainGaugeProgress) {
      mainGaugeProgress.style.strokeDasharray = `${MAIN_CIRCUMFERENCE}`;
      mainGaugeProgress.style.strokeDashoffset = `${MAIN_CIRCUMFERENCE}`;
    }

    const isContentEditable = inputEl.getAttribute('contenteditable') === 'true';

    const SAFE_RICH_TAGS = new Set([
      'P', 'DIV', 'BR', 'UL', 'OL', 'LI',
      'STRONG', 'B', 'EM', 'I', 'U',
      'BLOCKQUOTE', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6',
    ]);
    const BLOCK_RICH_TAGS = new Set([
      'P', 'DIV', 'LI', 'BLOCKQUOTE', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6',
    ]);
    const DROP_SUBTREE_TAGS = new Set([
      'SCRIPT', 'STYLE', 'NOSCRIPT', 'IFRAME', 'OBJECT', 'EMBED',
      'SVG', 'MATH', 'META', 'LINK', 'TITLE', 'HEAD', 'TEMPLATE',
    ]);

    /**
     * Recursively rebuild untrusted DOM nodes into a clean, attribute-free
     * allowlisted formatting tree (strictly safe against script/event injection).
     */
    function cloneSanitizedNodes(sourceParent, targetParent, doc) {
      for (let i = 0; i < sourceParent.childNodes.length; i++) {
        const child = sourceParent.childNodes[i];
        if (child.nodeType === Node.TEXT_NODE) {
          if (child.nodeValue) {
            targetParent.appendChild(doc.createTextNode(child.nodeValue));
          }
          continue;
        }
        if (child.nodeType !== Node.ELEMENT_NODE) continue;
        const tag = child.tagName.toUpperCase();
        if (DROP_SUBTREE_TAGS.has(tag)) continue;

        if (tag === 'BR') {
          targetParent.appendChild(doc.createElement('br'));
          continue;
        }

        if (SAFE_RICH_TAGS.has(tag)) {
          const cleanTag = tag === 'B' ? 'strong' : tag === 'I' ? 'em' : tag.toLowerCase();
          const cleanEl = doc.createElement(cleanTag);
          cloneSanitizedNodes(child, cleanEl, doc);
          targetParent.appendChild(cleanEl);
          continue;
        }

        // Preserve bold/italic semantics from Google Docs / Word <span> styles without copying raw attributes
        const weight = child.style ? String(child.style.fontWeight || '').toLowerCase() : '';
        const fontStyle = child.style ? String(child.style.fontStyle || '').toLowerCase() : '';
        const isBold = weight === 'bold' || Number(weight) >= 600;
        const isItalic = fontStyle === 'italic' || fontStyle === 'oblique';

        if (isBold || isItalic) {
          let outer = null;
          let inner = null;
          if (isBold) {
            outer = doc.createElement('strong');
            inner = outer;
          }
          if (isItalic) {
            const emEl = doc.createElement('em');
            if (inner) inner.appendChild(emEl);
            else outer = emEl;
            inner = emEl;
          }
          cloneSanitizedNodes(child, inner, doc);
          if (outer && outer.textContent) {
            targetParent.appendChild(outer);
          }
        } else {
          cloneSanitizedNodes(child, targetParent, doc);
        }
      }
    }

    function sanitizeRichHtmlToFragment(rawHtml, doc) {
      const frag = doc.createDocumentFragment();
      if (!rawHtml || typeof DOMParser === 'undefined') return frag;
      const parsed = new DOMParser().parseFromString(rawHtml, 'text/html');
      if (!parsed || !parsed.body) return frag;
      cloneSanitizedNodes(parsed.body, frag, doc);
      return frag;
    }

    /**
     * Extract clean text via editor.innerText for background calculations,
     * normalizing non-breaking spaces (\u00A0 -> " ") without altering visible editor HTML.
     */
    function getEditorText() {
      if (!isContentEditable) {
        return sanitizeTextForAnalysis(inputEl.value || '');
      }
      if (inputEl.childNodes.length === 0) return '';
      if (inputEl.childNodes.length === 1 && inputEl.firstChild.nodeType === Node.TEXT_NODE) {
        return sanitizeTextForAnalysis(inputEl.firstChild.nodeValue || '');
      }
      const raw = typeof inputEl.innerText === 'string' ? inputEl.innerText : inputEl.textContent || '';
      const clean = sanitizeTextForAnalysis(raw);
      if (clean.trim().length === 0 && !inputEl.querySelector('li, p, strong, em')) {
        return '';
      }
      return clean;
    }

    function setEditorText(str) {
      const normalized = String(str || '').replace(/\r\n?/g, '\n');
      if (!isContentEditable) {
        inputEl.value = normalized;
        return;
      }
      inputEl.textContent = normalized;
    }

    // Rich-text & plain-text paste handler for contenteditable:
    // preserves paragraphs, bold/italic, bullet/numbered lists, and line breaks safely.
    if (isContentEditable) {
      inputEl.addEventListener('paste', (event) => {
        event.preventDefault();
        const clipboard = event.clipboardData || window.clipboardData;
        const rawHtml = clipboard ? clipboard.getData('text/html') : '';
        const rawPlain = clipboard ? clipboard.getData('text/plain') : '';

        let nodeToInsert = null;
        if (rawHtml && rawHtml.trim().length > 0 && rawHtml.length <= 250000) {
          const sanitizedFrag = sanitizeRichHtmlToFragment(rawHtml, document);
          if (sanitizedFrag.textContent && sanitizedFrag.textContent.trim().length > 0) {
            nodeToInsert = sanitizedFrag;
          }
        }
        if (!nodeToInsert) {
          const plainText = String(rawPlain || '').replace(/\r\n?/g, '\n');
          nodeToInsert = document.createTextNode(plainText);
        }

        const selection = window.getSelection();
        if (selection && selection.rangeCount > 0 && inputEl.contains(selection.anchorNode)) {
          const range = selection.getRangeAt(0);
          range.deleteContents();
          const lastInserted =
            nodeToInsert.nodeType === Node.DOCUMENT_FRAGMENT_NODE
              ? nodeToInsert.lastChild
              : nodeToInsert;
          range.insertNode(nodeToInsert);
          if (lastInserted && inputEl.contains(lastInserted)) {
            range.setStartAfter(lastInserted);
            range.collapse(true);
            selection.removeAllRanges();
            selection.addRange(range);
          }
        } else {
          inputEl.appendChild(nodeToInsert);
        }

        updateLiveCounters();
      });
    }

    function getCurrentTheme() {
      return document.documentElement.getAttribute('data-theme') || 'dark';
    }

    function prefersReducedMotion() {
      return (
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      );
    }

    function renderMetricCardsShell() {
      if (!metricsGrid) return;
      metricsGrid.textContent = '';

      for (const def of METRIC_DEFINITIONS) {
        const card = document.createElement('article');
        card.className = 'metric-card';
        card.setAttribute('data-metric-id', def.id);

        const gaugeWrap = document.createElement('div');
        gaugeWrap.className = 'mini-gauge-wrap';

        const svgNS = 'http://www.w3.org/2000/svg';
        const svg = document.createElementNS(svgNS, 'svg');
        svg.setAttribute('class', 'gauge-svg');
        svg.setAttribute('viewBox', '0 0 60 60');
        svg.setAttribute('aria-hidden', 'true');

        const track = document.createElementNS(svgNS, 'circle');
        track.setAttribute('class', 'gauge-track');
        track.setAttribute('cx', '30');
        track.setAttribute('cy', '30');
        track.setAttribute('r', String(MINI_RADIUS));
        track.setAttribute('stroke-width', '5');

        const progress = document.createElementNS(svgNS, 'circle');
        progress.setAttribute('class', 'gauge-progress');
        progress.setAttribute('id', `mini-gauge-progress-${def.id}`);
        progress.setAttribute('cx', '30');
        progress.setAttribute('cy', '30');
        progress.setAttribute('r', String(MINI_RADIUS));
        progress.setAttribute('stroke-width', '5');
        progress.style.strokeDasharray = `${MINI_CIRCUMFERENCE}`;
        progress.style.strokeDashoffset = `${MINI_CIRCUMFERENCE}`;
        progress.style.stroke = getGaugeColor(0, getCurrentTheme());

        svg.appendChild(track);
        svg.appendChild(progress);

        const valueEl = document.createElement('span');
        valueEl.className = 'mini-gauge-value font-mono tabular-nums';
        valueEl.id = `mini-gauge-value-${def.id}`;
        valueEl.textContent = '0%';

        gaugeWrap.appendChild(svg);
        gaugeWrap.appendChild(valueEl);

        const info = document.createElement('div');
        info.className = 'metric-info';

        const headerLine = document.createElement('div');
        headerLine.className = 'metric-header-line';

        const title = document.createElement('h3');
        title.className = 'metric-name';
        title.textContent = def.name;

        const weight = document.createElement('span');
        weight.className = 'metric-weight font-mono tabular-nums';
        weight.textContent = `Evidence ${def.weightLabel}`;

        headerLine.appendChild(title);
        headerLine.appendChild(weight);

        const desc = document.createElement('p');
        desc.className = 'metric-desc';
        desc.textContent = def.description;

        const raw = document.createElement('p');
        raw.className = 'metric-raw font-mono tabular-nums';
        raw.id = `metric-raw-${def.id}`;
        raw.textContent = 'Awaiting analysis';

        info.appendChild(headerLine);
        info.appendChild(desc);
        info.appendChild(raw);

        card.appendChild(gaugeWrap);
        card.appendChild(info);
        metricsGrid.appendChild(card);
      }
    }

    function animateGauge({ key, circleEl, valueEl, circumference, targetScore, duration = 640 }) {
      if (!circleEl || !valueEl) return;

      if (activeAnimations.has(key)) {
        cancelAnimationFrame(activeAnimations.get(key));
        activeAnimations.delete(key);
      }

      const clampedTarget = clamp(targetScore, 0, 100);
      const theme = getCurrentTheme();

      if (prefersReducedMotion() || duration <= 0) {
        const finalOffset = circumference * (1 - clampedTarget / 100);
        circleEl.style.strokeDashoffset = `${finalOffset}`;
        circleEl.style.stroke = getGaugeColor(clampedTarget, theme);
        circleEl.setAttribute('data-current-score', String(clampedTarget));
        valueEl.textContent = `${Math.round(clampedTarget)}%`;
        return;
      }

      const startTime = performance.now();
      const startVal = parseFloat(circleEl.getAttribute('data-current-score') || '0') || 0;

      function tick(now) {
        const elapsed = now - startTime;
        const t = clamp(elapsed / duration, 0, 1);
        const eased = 1 - Math.pow(1 - t, 3);
        const current = startVal + (clampedTarget - startVal) * eased;

        const offset = circumference * (1 - current / 100);
        circleEl.style.strokeDashoffset = `${offset}`;
        circleEl.style.stroke = getGaugeColor(current, getCurrentTheme());
        valueEl.textContent = `${Math.round(current)}%`;

        if (t < 1) {
          const rafId = requestAnimationFrame(tick);
          activeAnimations.set(key, rafId);
        } else {
          circleEl.setAttribute('data-current-score', String(clampedTarget));
          circleEl.style.stroke = getGaugeColor(clampedTarget, getCurrentTheme());
          valueEl.textContent = `${Math.round(clampedTarget)}%`;
          activeAnimations.delete(key);
        }
      }

      const rafId = requestAnimationFrame(tick);
      activeAnimations.set(key, rafId);
    }

    function syncGaugeColorsForTheme() {
      const theme = getCurrentTheme();
      if (mainGaugeProgress) {
        const score = currentAnalysis ? currentAnalysis.overallScore : 0;
        mainGaugeProgress.style.stroke = getGaugeColor(score, theme);
      }
      if (currentAnalysis) {
        for (const m of currentAnalysis.metrics) {
          const el = document.getElementById(`mini-gauge-progress-${m.id}`);
          if (el) {
            el.style.stroke = getGaugeColor(m.score, theme);
          }
        }
      } else {
        for (const def of METRIC_DEFINITIONS) {
          const el = document.getElementById(`mini-gauge-progress-${def.id}`);
          if (el) {
            el.style.stroke = getGaugeColor(0, theme);
          }
        }
      }
    }

    window.addEventListener('themechange', syncGaugeColorsForTheme);

    function updateLiveCounters() {
      const text = getEditorText();
      // Keep :empty CSS placeholder clean when browser leaves a stray trailing <br>
      if (isContentEditable && text.length === 0 && inputEl.innerHTML !== '') {
        inputEl.textContent = '';
      }

      const stats = computeTextStats(text);
      const prefix = stats.isEstimated ? '~' : '';
      if (statChars) statChars.textContent = stats.characters.toLocaleString();
      if (statWords) statWords.textContent = `${prefix}${stats.wordCount.toLocaleString()}`;
      if (statSentences) statSentences.textContent = `${prefix}${stats.sentenceCount.toLocaleString()}`;
      if (statReading) statReading.textContent = stats.readingTimeLabel;

      if (stats.characters >= MIN_CHARACTERS && validationAlert) {
        validationAlert.classList.remove('is-visible');
        validationAlert.textContent = '';
      }
    }

    function showValidationError(message) {
      if (!validationAlert) return;
      validationAlert.textContent = message;
      validationAlert.classList.add('is-visible');
    }

    function updateLegendCounts(counts) {
      const types = ['buzzword', 'syntax', 'punctuation', 'sentence', 'trigram'];
      for (const t of types) {
        const badgeEl = document.getElementById(`legend-count-${t}`);
        if (badgeEl) {
          badgeEl.textContent = `(${counts ? counts[t] : 0})`;
        }
      }
    }

    function hasRichEditorFormatting() {
      if (!isContentEditable) return false;
      return Boolean(
        inputEl.querySelector('p, ul, ol, li, strong, b, em, i, u, blockquote, h1, h2, h3, h4, h5, h6')
      );
    }

    /**
     * Render rich formatted annotations (preserving paragraphs, bold/italic,
     * bulleted/numbered lists, and line breaks) using safe DOM manipulation only.
     */
    function renderRichFormattedAnnotation(baseAnalysis) {
      const richWrap = document.createElement('div');
      richWrap.className = 'annotated-prewrap annotated-rich';
      cloneSanitizedNodes(inputEl, richWrap, document);

      // Build an exact 1:1 text-node map over the cloned safe DOM
      const textEntries = [];
      const flatParts = [];
      let offset = 0;

      function indexTree(parent) {
        for (let i = 0; i < parent.childNodes.length; i++) {
          const child = parent.childNodes[i];
          if (child.nodeType === Node.TEXT_NODE) {
            const rawVal = child.nodeValue || '';
            if (rawVal.length > 0) {
              // Keep exact 1:1 character length while normalizing \u00A0 -> ' ' in shadow text
              const shadow = rawVal.replace(/\u00A0/g, ' ');
              textEntries.push({
                node: child,
                raw: rawVal,
                start: offset,
                end: offset + shadow.length,
              });
              flatParts.push(shadow);
              offset += shadow.length;
            }
          } else if (child.nodeType === Node.ELEMENT_NODE) {
            const tag = child.tagName.toUpperCase();
            if (tag === 'BR') {
              flatParts.push('\n');
              offset += 1;
              continue;
            }
            const isBlock = BLOCK_RICH_TAGS.has(tag);
            if (isBlock && offset > 0 && !flatParts[flatParts.length - 1]?.endsWith('\n')) {
              flatParts.push('\n');
              offset += 1;
            }
            indexTree(child);
            if (isBlock && !flatParts[flatParts.length - 1]?.endsWith('\n')) {
              flatParts.push('\n');
              offset += 1;
            }
          }
        }
      }

      indexTree(richWrap);
      const flatText = flatParts.join('');
      const payload = buildAnnotationPayload(flatText, { windows: [flatText] });
      updateLegendCounts(payload.highlightCounts);

      const uniformRanges = payload.sentences
        .filter((s) => payload.uniformSentenceSet.has(s.start))
        .map((s) => ({
          start: s.start,
          end: s.end,
          wordCount: s.words.length,
        }));

      for (const entry of textEntries) {
        const overlappingSpans = payload.inlineSpans.filter(
          (sp) => sp.start < entry.end && sp.end > entry.start
        );
        const overlappingUniform = uniformRanges.filter(
          (u) => u.start < entry.end && u.end > entry.start
        );

        if (overlappingSpans.length === 0 && overlappingUniform.length === 0) {
          continue;
        }

        const cutPoints = new Set([entry.start, entry.end]);
        for (const sp of overlappingSpans) {
          cutPoints.add(Math.max(entry.start, sp.start));
          cutPoints.add(Math.min(entry.end, sp.end));
        }
        for (const u of overlappingUniform) {
          cutPoints.add(Math.max(entry.start, u.start));
          cutPoints.add(Math.min(entry.end, u.end));
        }
        const sortedPoints = [...cutPoints].sort((a, b) => a - b);

        const frag = document.createDocumentFragment();
        for (let i = 0; i < sortedPoints.length - 1; i++) {
          const segStart = sortedPoints[i];
          const segEnd = sortedPoints[i + 1];
          if (segEnd <= segStart) continue;

          const segText = entry.raw.slice(segStart - entry.start, segEnd - entry.start);
          const activeSpan = overlappingSpans.find(
            (sp) => sp.start <= segStart && sp.end >= segEnd
          );
          const activeUniform = overlappingUniform.find(
            (u) => u.start <= segStart && u.end >= segEnd
          );

          let node = document.createTextNode(segText);

          if (activeSpan) {
            const tokenEl = document.createElement('span');
            tokenEl.className = `hl-token hl-${activeSpan.type}`;
            tokenEl.setAttribute('tabindex', '0');
            tokenEl.setAttribute('data-tooltip', activeSpan.tooltip);
            tokenEl.appendChild(node);
            if (segEnd === activeSpan.end) {
              const badgeEl = document.createElement('span');
              badgeEl.className = 'hl-badge';
              badgeEl.setAttribute('aria-hidden', 'true');
              badgeEl.textContent = activeSpan.badge;
              tokenEl.appendChild(badgeEl);
            }
            node = tokenEl;
          }

          if (activeUniform) {
            const sentEl = document.createElement('span');
            sentEl.className = 'hl-sentence';
            sentEl.setAttribute(
              'data-tooltip',
              `Uniform sentence rhythm: ${activeUniform.wordCount} words (within 16-22 word robotic window; excerpt avg ${payload.meanSentenceLength.toFixed(1)} words)`
            );
            sentEl.appendChild(node);
            if (segEnd === activeUniform.end) {
              const sentBadge = document.createElement('span');
              sentBadge.className = 'hl-badge hl-sentence-badge';
              sentBadge.setAttribute('aria-hidden', 'true');
              sentBadge.textContent = '[Uniform Sentence]';
              sentEl.appendChild(sentBadge);
            }
            node = sentEl;
          }

          frag.appendChild(node);
        }

        if (entry.node.parentNode) {
          entry.node.parentNode.replaceChild(frag, entry.node);
        }
      }

      annotatedOutput.appendChild(richWrap);
      return baseAnalysis;
    }

    function renderAnnotatedBreakdown(analysis) {
      if (!annotatedOutput) return;
      annotatedOutput.textContent = '';

      if (!analysis || !analysis.annotatedText) {
        const wrap = document.createElement('div');
        wrap.className = 'annotated-empty-wrap';

        const disclaimer = document.createElement('p');
        disclaimer.className = 'annotated-disclaimer';
        const strongNote = document.createElement('strong');
        strongNote.textContent = 'Note:';
        disclaimer.appendChild(strongNote);
        disclaimer.appendChild(
          document.createTextNode(
            ' This tool provides a probabilistic stylometric analysis, not definitive proof. Results are not guaranteed to be 100% accurate and should be used for informational and preliminary screening purposes only.'
          )
        );

        const empty = document.createElement('p');
        empty.className = 'annotated-empty';
        empty.textContent =
          'Run an analysis to inspect inline Multi-LLM clichés, syntactic parallelism, punctuation markers, uniform sentence rhythms, and repeated 3-grams.';

        wrap.appendChild(disclaimer);
        wrap.appendChild(empty);
        annotatedOutput.appendChild(wrap);
        updateLegendCounts(null);
        return;
      }

      // Preserve rich pasted HTML formatting (paragraphs, bold/italic, bullet/numbered lists)
      if (!analysis.isExcerpt && hasRichEditorFormatting()) {
        renderRichFormattedAnnotation(analysis);
        return;
      }

      updateLegendCounts(analysis.highlightCounts);
      const text = analysis.annotatedText;

      if (analysis.isExcerpt) {
        const note = document.createElement('p');
        note.className = 'annotated-excerpt-note font-mono';
        note.textContent =
          `Large document detected (${analysis.stats.characters.toLocaleString()} chars). Showing annotated representative excerpts from beginning, middle, and end strata.`;
        annotatedOutput.appendChild(note);
      }

      const uniformRanges = analysis.sentences
        .filter((s) => analysis.uniformSentenceSet.has(s.start))
        .map((s) => ({
          start: s.start,
          end: s.end,
          wordCount: s.words.length,
        }));

      function appendInlineSlice(container, sliceStart, sliceEnd) {
        let cursor = sliceStart;
        const overlapping = analysis.inlineSpans.filter(
          (sp) => sp.start >= sliceStart && sp.end <= sliceEnd
        );

        for (const sp of overlapping) {
          if (sp.start > cursor) {
            container.appendChild(document.createTextNode(text.slice(cursor, sp.start)));
          }

          const tokenEl = document.createElement('span');
          tokenEl.className = `hl-token hl-${sp.type}`;
          tokenEl.setAttribute('tabindex', '0');
          tokenEl.setAttribute('data-tooltip', sp.tooltip);
          tokenEl.appendChild(document.createTextNode(text.slice(sp.start, sp.end)));

          const badgeEl = document.createElement('span');
          badgeEl.className = 'hl-badge';
          badgeEl.setAttribute('aria-hidden', 'true');
          badgeEl.textContent = sp.badge;
          tokenEl.appendChild(badgeEl);

          container.appendChild(tokenEl);
          cursor = sp.end;
        }

        if (cursor < sliceEnd) {
          container.appendChild(document.createTextNode(text.slice(cursor, sliceEnd)));
        }
      }

      // Preserve exact paragraph & line-break formatting (white-space: pre-wrap)
      const block = document.createElement('div');
      block.className = 'annotated-prewrap';

      let cursor = 0;
      for (const u of uniformRanges) {
        if (u.start > cursor) {
          appendInlineSlice(block, cursor, u.start);
        }

        const sentEl = document.createElement('span');
        sentEl.className = 'hl-sentence';
        sentEl.setAttribute(
          'data-tooltip',
          `Uniform sentence rhythm: ${u.wordCount} words (within 16-22 word robotic window; excerpt avg ${analysis.meanSentenceLength.toFixed(1)} words)`
        );
        appendInlineSlice(sentEl, u.start, u.end);

        const sentBadge = document.createElement('span');
        sentBadge.className = 'hl-badge hl-sentence-badge';
        sentBadge.setAttribute('aria-hidden', 'true');
        sentBadge.textContent = '[Uniform Sentence]';
        sentEl.appendChild(sentBadge);

        block.appendChild(sentEl);
        cursor = u.end;
      }

      if (cursor < text.length) {
        appendInlineSlice(block, cursor, text.length);
      }

      annotatedOutput.appendChild(block);
    }

    function runAnalysis() {
      const rawText = getEditorText();
      const trimmedLen = rawText.trim().length;

      if (trimmedLen < MIN_CHARACTERS) {
        showValidationError(
          `Please enter at least ${MIN_CHARACTERS} characters for reliable stylometric analysis (currently ${trimmedLen} character${trimmedLen === 1 ? '' : 's'}).`
        );
        inputEl.focus();
        return;
      }

      if (validationAlert) {
        validationAlert.classList.remove('is-visible');
        validationAlert.textContent = '';
      }

      const analysis = analyzeText(rawText);
      currentAnalysis = analysis;
      currentSourceText = rawText;

      animateGauge({
        key: 'main',
        circleEl: mainGaugeProgress,
        valueEl: mainGaugeValue,
        circumference: MAIN_CIRCUMFERENCE,
        targetScore: analysis.overallScore,
        duration: 700,
      });

      if (verdictLabel) {
        verdictLabel.textContent = analysis.verdict.label;
      }
      if (verdictExplanation) {
        verdictExplanation.textContent = analysis.verdict.explanation;
      }
      if (samplingMeta) {
        samplingMeta.textContent = `Logistic Regression (Version 3.2) · ${analysis.sampling.strategyLabel}`;
      }

      for (const m of analysis.metrics) {
        const progressEl = document.getElementById(`mini-gauge-progress-${m.id}`);
        const valueEl = document.getElementById(`mini-gauge-value-${m.id}`);
        const rawEl = document.getElementById(`metric-raw-${m.id}`);

        animateGauge({
          key: `metric-${m.id}`,
          circleEl: progressEl,
          valueEl,
          circumference: MINI_CIRCUMFERENCE,
          targetScore: m.score,
          duration: 620,
        });

        if (rawEl) {
          rawEl.textContent = m.rawSummary;
        }
      }

      renderAnnotatedBreakdown(analysis);

      if (exportBtn) exportBtn.disabled = false;
      if (copyBtn) copyBtn.disabled = false;
    }

    function resetWorkspace() {
      setEditorText('');
      currentAnalysis = null;
      currentSourceText = '';
      updateLiveCounters();

      if (validationAlert) {
        validationAlert.classList.remove('is-visible');
        validationAlert.textContent = '';
      }

      animateGauge({
        key: 'main',
        circleEl: mainGaugeProgress,
        valueEl: mainGaugeValue,
        circumference: MAIN_CIRCUMFERENCE,
        targetScore: 0,
        duration: 320,
      });

      if (verdictLabel) {
        verdictLabel.textContent = 'Ready for Analysis';
      }
      if (verdictExplanation) {
        verdictExplanation.textContent =
          'Paste at least 100 characters of text (up to 100M+ characters) or load a sample passage to run the scale-invariant multi-window engine.';
      }
      if (samplingMeta) {
        samplingMeta.textContent = 'Logistic Regression (Version 3.2)';
      }

      for (const def of METRIC_DEFINITIONS) {
        const progressEl = document.getElementById(`mini-gauge-progress-${def.id}`);
        const valueEl = document.getElementById(`mini-gauge-value-${def.id}`);
        const rawEl = document.getElementById(`metric-raw-${def.id}`);

        animateGauge({
          key: `metric-${def.id}`,
          circleEl: progressEl,
          valueEl,
          circumference: MINI_CIRCUMFERENCE,
          targetScore: 0,
          duration: 280,
        });

        if (rawEl) {
          rawEl.textContent = 'Awaiting analysis';
        }
      }

      renderAnnotatedBreakdown(null);

      if (exportBtn) exportBtn.disabled = true;
      if (copyBtn) copyBtn.disabled = true;
      inputEl.focus();
    }

    function handleExportReport() {
      if (!currentAnalysis) return;
      const content = buildScientificReport(currentAnalysis, currentSourceText);
      const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
      const link = document.createElement('a');
      link.href = url;
      link.download = `ai-text-detector-report-${stamp}.txt`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    async function handleCopySummary() {
      if (!currentAnalysis) return;
      const summary = buildSummaryText(currentAnalysis);
      let copied = false;

      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        try {
          await navigator.clipboard.writeText(summary);
          copied = true;
        } catch (_err) {
          copied = false;
        }
      }

      if (!copied) {
        const helper = document.createElement('textarea');
        helper.value = summary;
        helper.setAttribute('readonly', '');
        helper.style.position = 'fixed';
        helper.style.opacity = '0';
        document.body.appendChild(helper);
        helper.select();
        try {
          document.execCommand('copy');
          copied = true;
        } catch (_err) {
          copied = false;
        }
        document.body.removeChild(helper);
      }

      if (copied && copyFeedback) {
        copyFeedback.textContent = 'Summary copied';
        copyFeedback.classList.add('is-visible');
        setTimeout(() => {
          copyFeedback.classList.remove('is-visible');
        }, 2200);
      }
    }

    if (legendBar && annotatedOutput) {
      legendBar.addEventListener('click', (event) => {
        const btn = event.target.closest('.legend-toggle');
        if (!btn) return;
        const filterType = btn.getAttribute('data-filter');
        if (!filterType) return;
        const currentlyActive = btn.getAttribute('aria-pressed') === 'true';
        const nextActive = !currentlyActive;
        btn.setAttribute('aria-pressed', nextActive ? 'true' : 'false');
        annotatedOutput.classList.toggle(`hide-${filterType}`, !nextActive);
      });
    }

    function showTooltipFor(targetEl) {
      if (!tooltipEl || !targetEl) return;
      const message = targetEl.getAttribute('data-tooltip');
      if (!message) return;

      const classList = targetEl.classList;
      if (
        (classList.contains('hl-buzzword') && annotatedOutput.classList.contains('hide-buzzword')) ||
        (classList.contains('hl-syntax') && annotatedOutput.classList.contains('hide-syntax')) ||
        (classList.contains('hl-punctuation') && annotatedOutput.classList.contains('hide-punctuation')) ||
        (classList.contains('hl-sentence') && annotatedOutput.classList.contains('hide-sentence')) ||
        (classList.contains('hl-trigram') && annotatedOutput.classList.contains('hide-trigram'))
      ) {
        return;
      }

      tooltipEl.textContent = message;
      tooltipEl.classList.add('is-visible');

      const rect = targetEl.getBoundingClientRect();
      const tipRect = tooltipEl.getBoundingClientRect();
      const margin = 10;

      let left = rect.left + rect.width / 2 - tipRect.width / 2;
      left = clamp(left, margin, window.innerWidth - tipRect.width - margin);

      let top = rect.top - tipRect.height - 8;
      if (top < margin) {
        top = rect.bottom + 8;
      }

      tooltipEl.style.left = `${Math.round(left)}px`;
      tooltipEl.style.top = `${Math.round(top)}px`;
    }

    function hideTooltip() {
      if (!tooltipEl) return;
      tooltipEl.classList.remove('is-visible');
    }

    if (annotatedOutput) {
      annotatedOutput.addEventListener('mouseover', (event) => {
        const target = event.target.closest('[data-tooltip]');
        if (target) {
          showTooltipFor(target);
        } else {
          hideTooltip();
        }
      });

      annotatedOutput.addEventListener('mouseout', (event) => {
        const related = event.relatedTarget;
        if (!related || !annotatedOutput.contains(related) || !related.closest('[data-tooltip]')) {
          hideTooltip();
        }
      });

      annotatedOutput.addEventListener('focusin', (event) => {
        const target = event.target.closest('[data-tooltip]');
        if (target) showTooltipFor(target);
      });

      annotatedOutput.addEventListener('focusout', hideTooltip);
    }

    inputEl.addEventListener('input', updateLiveCounters);

    if (analyzeBtn) {
      analyzeBtn.addEventListener('click', runAnalysis);
    }

    if (loadAiBtn) {
      loadAiBtn.addEventListener('click', () => {
        setEditorText(SAMPLE_AI_TEXT);
        updateLiveCounters();
        runAnalysis();
      });
    }

    if (loadHumanBtn) {
      loadHumanBtn.addEventListener('click', () => {
        setEditorText(SAMPLE_HUMAN_TEXT);
        updateLiveCounters();
        runAnalysis();
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener('click', resetWorkspace);
    }

    if (exportBtn) {
      exportBtn.addEventListener('click', handleExportReport);
    }

    if (copyBtn) {
      copyBtn.addEventListener('click', handleCopySummary);
    }

    renderMetricCardsShell();
    updateLiveCounters();
    renderAnnotatedBreakdown(null);
  });
}
