// Pure-JS port of address_extract/tokenization.py + features.py.
// Deterministic hashed features shared by training (Python) and the browser/Node runtime.

const TOKEN_RE = /[\p{L}\p{N}_]+(?:[.'’\-/][\p{L}\p{N}_]+)*|[^\s\p{L}\p{N}_]/gu;
const DIGITS_RE = /\d/g;
const PHONE_LIKE_RE = /^\+?[\d\s().\-/]{7,}$/;
const HOUSE_LIKE_RE = /^\d{1,4}[A-Za-z]?$/;
const FLAT_LIKE_RE = /^\d{1,4}[A-Za-z]?\/\d{1,3}[A-Za-z]?$/;
const DATE_LIKE_RE = /^\d{1,4}[.\-/]\d{1,2}[.\-/]\d{1,2,4}$/;
const URL_RE = /^(?:https?:\/\/|www\.)/i;
const ALNUM_RE = /[\p{L}\p{N}]/u;
const ALPHA_RE = /\p{L}/u;
const DIGIT_RE = /\p{Nd}/u;
const UPPER_RE = /\p{Uppercase}/u;
const LOWER_RE = /\p{Lowercase}/u;
const KEY_LOOKBACK_RE = /([\p{L}\p{N}_'\-\/ ]{1,60}?)\s*$/u;
const KEY_NORM_RE = /[^a-z0-9]/g;

const FOLD_EXTRA = {
  'ł': 'l', 'Ł': 'l', 'ø': 'o', 'Ø': 'o', 'đ': 'd', 'Đ': 'd', 'ð': 'd', 'Ð': 'd',
  'ß': 'ss', 'æ': 'ae', 'Æ': 'ae', 'œ': 'oe', 'Œ': 'oe', 'ı': 'i', 'þ': 'th', 'Þ': 'th',
  'ħ': 'h', 'ŧ': 't', 'Ŧ': 't',
};

// ---- CRC32 (matches Python zlib.crc32(bytes)) ----
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

const encoder = new TextEncoder();

function crc32(str) {
  const bytes = encoder.encode(str);
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

export function fold(s) {
  s = s.normalize('NFKD').replace(/\p{Mn}/gu, '');
  let out = '';
  for (const ch of s) out += FOLD_EXTRA[ch] ?? ch;
  return out.toLowerCase();
}

export function normWord(tok) {
  return fold(tok).replace(DIGITS_RE, '0');
}

export function wordShape(tok) {
  let out = '';
  let prev = '';
  for (const ch of tok) {
    let c;
    if (UPPER_RE.test(ch)) c = 'X';
    else if (LOWER_RE.test(ch)) c = 'x';
    else if (DIGIT_RE.test(ch)) c = 'd';
    else c = 'p';
    if (c !== prev) { out += c; prev = c; }
  }
  return out.slice(0, 12) || 'p';
}

export function tokenizeWithOffsets(text) {
  const out = [];
  for (const m of text.matchAll(TOKEN_RE)) {
    out.push({ text: m[0], start: m.index, end: m.index + m[0].length });
  }
  return out;
}

function cpLen(s) {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

function lenBucket(n) {
  if (n <= 1) return '1';
  if (n <= 2) return '2';
  if (n <= 3) return '3';
  if (n <= 4) return '4';
  if (n <= 5) return '5';
  if (n <= 8) return '6-8';
  if (n <= 12) return '9-12';
  return '13+';
}

function stripChars(s, chars) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

export function createFeatureExtractor(lexiconJson, sizes) {
  const F = lexiconJson.features;
  const sets = {};
  for (const key of ['cities', 'countries', 'regions', 'region_codes', 'street_prefixes', 'street_words',
    'titles', 'first_names', 'last_names', 'company_words', 'company_suffixes', 'units']) {
    sets[key] = new Set(F[key]);
  }
  const labelFields = F.label_fields;
  const keyMap = F.key_map;
  const jsonKeyAliases = F.json_key_aliases;
  const HOUSE_KEYWORDS = new Set(['nr', 'no', 'number', 'numer', 'domu', 'house', 'hausnummer']);

  const pcRegex = {};
  for (const [iso, pattern] of Object.entries(F.pc_regex)) pcRegex[iso] = new RegExp(pattern, F.pc_regex_flags[iso] || '');
  const pcPairRegex = {};
  for (const [iso, v] of Object.entries(F.pc_pair_regex)) pcPairRegex[iso] = new RegExp(v.source, v.flags || '');

  const bucket = (kind, s) => (crc32(kind + '\x1f' + s) % sizes[kind]) + 1;

  // caches
  const wordIdCache = new Map();
  const charIdsCache = new Map();
  const shapeIdCache = new Map();
  const ctxWordIdCache = new Map();
  const tokenFeatCache = new Map();
  const pcMatchCache = new Map();
  const keyClassCache = new Map();

  function wordId(norm) {
    let v = wordIdCache.get(norm);
    if (v === undefined) { v = bucket('word', norm); wordIdCache.set(norm, v); }
    return v;
  }

  function charNgramIds(norm) {
    let v = charIdsCache.get(norm);
    if (v !== undefined) return v;
    const padded = `<${norm}>`;
    const chars = [...padded];
    const out = [];
    for (const size of [2, 3, 4]) {
      if (chars.length < size) continue;
      for (let i = 0; i + size <= chars.length; i++) {
        out.push(bucket('char', `${size}:${chars.slice(i, i + size).join('')}`));
      }
    }
    v = out.length ? out : [bucket('char', '<empty>')];
    charIdsCache.set(norm, v);
    return v;
  }

  function shapeId(shape) {
    let v = shapeIdCache.get(shape);
    if (v === undefined) { v = bucket('ctx', `shape:${shape}`); shapeIdCache.set(shape, v); }
    return v;
  }

  function ctxWordId(offset, norm) {
    const key = `${offset}\x1f${norm}`;
    let v = ctxWordIdCache.get(key);
    if (v === undefined) { v = bucket('ctx', `${offset}:w:${norm}`); ctxWordIdCache.set(key, v); }
    return v;
  }

  function postcodeMatches(tokUpper) {
    let v = pcMatchCache.get(tokUpper);
    if (v !== undefined) return v;
    v = [];
    if (/[0-9]/.test(tokUpper) && tokUpper.length >= 4 && tokUpper.length <= 10) {
      for (const [iso, rx] of Object.entries(pcRegex)) {
        if (rx.test(tokUpper)) v.push(iso);
      }
    }
    pcMatchCache.set(tokUpper, v);
    return v;
  }

  function tokenFeatureStrings(tok) {
    let cached = tokenFeatCache.get(tok);
    if (cached !== undefined) return cached;
    const f = fold(tok);
    const nw = normWord(tok);
    const shape = wordShape(tok);
    const feats = [`shape:${shape}`, `len:${lenBucket(cpLen(nw))}`];
    const chars = [...tok];
    const alphaChars = chars.filter((c) => ALPHA_RE.test(c));
    const hasDigit = chars.some((c) => DIGIT_RE.test(c));
    const hasAlpha = alphaChars.length > 0;
    if (hasDigit && !hasAlpha) feats.push('only_digits');
    else if (hasAlpha && !hasDigit) feats.push('only_alpha');
    else if (hasAlpha && hasDigit) feats.push('alnum');
    if (alphaChars.length) {
      const allUpper = alphaChars.every((c) => UPPER_RE.test(c));
      if (allUpper) feats.push('all_upper');
    }
    const firstCh = chars[0] || '';
    const firstUpper = UPPER_RE.test(firstCh);
    const firstLower = LOWER_RE.test(firstCh);
    if (firstUpper && chars.some((c) => LOWER_RE.test(c))) feats.push('title_or_cap');
    if (tok.includes('@')) feats.push('has_at');
    if (tok.includes('.')) feats.push('has_dot');
    if (tok.includes('/')) feats.push('has_slash');
    if (tok.includes('-')) feats.push('has_dash');
    if (tok.includes('+')) feats.push('has_plus');
    if (firstCh === '+') feats.push('starts_plus');
    else if (DIGIT_RE.test(firstCh)) feats.push('starts_digit');
    else if (firstUpper) feats.push('starts_upper');
    else if (firstLower) feats.push('starts_lower');

    if (PHONE_LIKE_RE.test(tok)) {
      let digits = 0;
      for (const c of chars) if (DIGIT_RE.test(c)) digits++;
      if (digits >= 7) {
        feats.push('phone_like');
        if (tok.startsWith('+') || tok.startsWith('00')) feats.push('phone_intl');
      }
    }
    if (HOUSE_LIKE_RE.test(tok)) {
      feats.push('house_like');
      if (tok.length === 4 && (tok.startsWith('19') || tok.startsWith('20')) && /^\d+$/.test(tok)) feats.push('year_like');
    }
    if (FLAT_LIKE_RE.test(tok)) feats.push('flat_like');
    if (DATE_LIKE_RE.test(tok)) feats.push('date_like');
    if (URL_RE.test(tok)) feats.push('url_like');

    const pcs = postcodeMatches(tok.toUpperCase());
    if (pcs.length) {
      if (pcs.length === 1) feats.push(`pc:${pcs[0]}`);
      else {
        feats.push('pc:any');
        if (feats.length < 40) for (const iso of pcs.slice(0, 6)) feats.push(`pc_amb:${iso}`);
      }
    }

    if (sets.countries.has(f)) feats.push('is_country');
    if (sets.regions.has(f) || sets.region_codes.has(f)) feats.push('is_region');
    if (sets.cities.has(f)) feats.push('is_city');
    if (sets.street_prefixes.has(f)) feats.push('is_street_prefix');
    if (sets.street_words.has(f)) feats.push('is_street_word');
    if (sets.titles.has(f)) feats.push('is_title');
    if (sets.first_names.has(f)) feats.push('is_first_name');
    if (sets.last_names.has(f)) feats.push('is_last_name');
    if (sets.company_words.has(f)) feats.push('is_company_word');
    if (sets.company_suffixes.has(f)) feats.push('is_company_suffix');
    if (sets.units.has(f)) feats.push('is_unit_word');
    for (const field of (labelFields[f] || [])) feats.push(`label:${field}`);
    tokenFeatCache.set(tok, feats);
    return feats;
  }

  function classifyKey(phrase) {
    let cached = keyClassCache.get(phrase);
    if (cached !== undefined) return cached;
    let result = null;
    const kn = fold(phrase).replace(KEY_NORM_RE, '');
    if (kn) {
      if (Object.hasOwn(keyMap, kn)) result = keyMap[kn];
      if (!result) {
        const words = fold(phrase).split(/[\s_\-]+/).filter(Boolean);
        for (const take of [2, 3]) {
          if (words.length >= take) {
            const cand = words.slice(-take).join('');
            if (Object.hasOwn(keyMap, cand)) { result = keyMap[cand]; break; }
          }
        }
      }
      if (!result) {
        outer: for (const [field, keys] of Object.entries(jsonKeyAliases)) {
          for (const k of keys) {
            const kk = fold(k).replace(KEY_NORM_RE, '');
            if (kk.length >= 5 && (kn.endsWith(kk) || kn === kk)) { result = field; break outer; }
          }
        }
      }
    }
    keyClassCache.set(phrase, result);
    return result;
  }

  function keyFeature(text, tokenStart) {
    const seg = text.slice(Math.max(0, tokenStart - 80), tokenStart);
    const pos = Math.max(seg.lastIndexOf(':'), seg.lastIndexOf('='));
    if (pos < 0) return null;
    const after = seg.slice(pos + 1);
    const afterTrim = after.trim();
    if (afterTrim && /[\n;|]/.test(after)) return null;
    if (after.includes('\n') && after.split('\n').length - 1 > 2) return null;
    if (/[{}[\]]/.test(after)) return null;
    if ((after.match(/"/g) || []).length > 1) return null;
    if ((after.match(/'/g) || []).length > 1) return null;
    const stripped = after.trimStart();
    if (stripped[0] === ',' || stripped[0] === ':') return null;
    let before = seg.slice(0, pos).trimEnd();
    if (before.endsWith('"') || before.endsWith("'")) before = before.slice(0, -1).trimEnd();
    // last chars must be acceptable key characters (Python regex search at end)
    let m = null;
    const tailMatch = before.match(KEY_LOOKBACK_RE);
    if (tailMatch && !/[.,:;!?()[\]{}]/.test(before.slice(-1))) m = tailMatch;
    if (!m) return null;
    let phrase = stripChars(m[1].trim(), '"\'');
    if (!phrase || cpLen(phrase) > 40) return null;
    return classifyKey(phrase);
  }

  function extractFeatures(text, tokens) {
    const n = tokens.length;
    if (!n) return { word: [], char: [], ctx: [], feat: [] };
    const raws = tokens.map((t) => t.text);
    const norms = raws.map(normWord);
    const shapes = raws.map(wordShape);

    const pairHits = new Array(n).fill(null);
    if (n > 1) {
      for (let i = 0; i < n - 1; i++) {
        const a = raws[i], b = raws[i + 1];
        if (!(ALNUM_RE.test(a[0] || '') && ALNUM_RE.test(b[0] || ''))) continue;
        if (!(DIGIT_RE.test(a) || DIGIT_RE.test(b))) continue;
        const pair = `${a} ${b}`;
        const hits = [];
        for (const [iso, rx] of Object.entries(pcPairRegex)) if (rx.test(pair)) hits.push(iso);
        if (hits.length) { pairHits[i] = hits; pairHits[i + 1] = hits; }
      }
    }

    const word = new Array(n);
    const char = new Array(n);
    const ctx = new Array(n);
    const feat = new Array(n);
    let prevEnd = 0;
    for (let i = 0; i < n; i++) {
      const tok = raws[i], start = tokens[i].start, end = tokens[i].end;
      word[i] = wordId(norms[i]);
      char[i] = charNgramIds(norms[i]);

      const c = [];
      for (const off of [-2, -1, 1, 2]) {
        const j = i + off;
        if (j >= 0 && j < n) {
          c.push(ctxWordId(off, norms[j]));
          c.push(shapeId(shapes[j]));
        }
      }
      ctx[i] = c;

      const gap = text.slice(prevEnd, start);
      prevEnd = end;

      const strings = tokenFeatureStrings(tok).slice();
      if (i === 0) strings.push('gap:start');
      else if (gap.includes('\n')) {
        strings.push('gap:nl');
        if (gap.split('\n').length - 1 > 1) strings.push('gap:blank_line');
      } else if (gap.includes('\t')) strings.push('gap:tab');
      else if (gap === '') strings.push('gap:none');
      else strings.push('gap:space');
      if (i === n - 1) strings.push('pos:last');
      else if (i === 0) strings.push('pos:first');

      const hits = pairHits[i];
      if (hits) {
        if (hits.length === 1) strings.push(`pc_pair:${hits[0]}`);
        else strings.push('pc_pair:any');
      }

      const keyField = keyFeature(text, start);
      if (keyField !== null && keyField !== undefined) strings.push(`key:${keyField}`);

      if (i > 0) {
        const prevF = stripChars(fold(raws[i - 1]), '.');
        if (sets.units.has(prevF)) strings.push('prev_unit');
        if (HOUSE_KEYWORDS.has(prevF)) strings.push('prev_house_kw');
      }

      feat[i] = strings.map((s) => bucket('feat', s));
    }
    return { word, char, ctx, feat };
  }

  return { extractFeatures, tokenizeWithOffsets };
}
