// Pure-JS port of address_extract/assemble.py + normalize.py.
// Spans → address clusters / persons / phones → normalized records.
// Phone normalization is a lightweight E.164 approximation (no libphonenumber metadata):
// phoneType is null and a few transliteration edge cases may differ from the Python version.

const ALPHA_STR = /^[\p{L}]+$/u;
const UPPER_CHAR = /\p{Lu}/u;
const LOWER_CHAR = /\p{Ll}/u;
const ORG_TYPE_HINTS = new Set([
  'organization', 'localbusiness', 'corporation', 'store', 'place',
  'professionalservice', 'restaurant', 'hotel', 'hospital', 'school',
  'college', 'university', 'ngo', 'governmentorganization', 'sportsorganization',
  'newsmediaorganization', 'medicalorganization', 'automotivebusiness',
]);
const ADDR_TYPES = new Set(['STREET', 'HOUSE', 'FLAT', 'CITY', 'REGION', 'POSTCODE', 'COUNTRY', 'COUNTRY_CODE']);
const NAME_TYPES = new Set(['FIRST_NAME', 'LAST_NAME']);
const EMPTY_RECORD_FIELDS = [
  'firstName', 'lastName', 'phoneNumber', 'phoneNumbers', 'phoneCountryCode', 'phoneType',
  'street', 'house', 'flat', 'postCode', 'zipCode', 'city', 'region', 'country', 'countryCode',
];
const UNIT_CONTEXT_RE = /(?:apt|apartment|suite|ste|unit|flat|#|lokal|mieszkanie|mieszk|m\.|lok\.?|pok\.?|office|oficina|appt|appartement|wohnung|whg|оф[іи]с|кв\.?|biuro|sala|room|zimmer|büro|ap\.?)\s*\.?\s*$/i;
const STREET_PREFIX_RE = /^(?:ul\.?|ulica|al\.?|aleja|os\.?|osiedle|pl\.?|plac|вул\.?|вулиця|просп\.?|бульв\.?|пл\.?|пров\.?)\s+/iu;
const NUM_DIGITS_RE = /^\d+$/;

function stripChars(s, chars) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

function isUpperStr(s) {
  let cased = 0;
  for (const c of s) {
    const up = UPPER_CHAR.test(c);
    const low = LOWER_CHAR.test(c);
    if (up || low) {
      cased++;
      if (!up) return false;
    }
  }
  return cased > 0;
}

function cpLen(s) {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

export function createPostprocessor(lexiconJson) {
  const N = lexiconJson.normalize;
  const countries = N.countries;
  const aliasToIso = N.alias_to_iso;
  const iso3ToIso2 = N.iso3_to_iso2;
  const callingToIso = N.calling_to_iso;
  const digitsOnly = N.postcode_digits_only;
  const postcodeFormats = N.postcode_formats;
  const cityIndex = N.city_index;
  const ALL_ISOS = Object.keys(countries);
  const ALL_CALLINGS = new Set(ALL_ISOS.map((iso) => countries[iso].calling));

  const aliasKeys = Object.entries(aliasToIso).sort((a, b) => cpLen(b[0]) - cpLen(a[0]));

  // compiled postcode validators (case-sensitive; callers upper-case the input)
  const postcodeRe = {};
  for (const [iso, v] of Object.entries(postcodeFormats)) postcodeRe[iso] = new RegExp(v.pattern);

  // ---- small text helpers -------------------------------------------------
  function normKey(s) {
    s = s.normalize('NFKD').replace(/\p{Mn}/gu, '');
    return s.replace(/\s+/g, ' ').trim().toLowerCase();
  }

  function normAlias(s) {
    s = s.normalize('NFKD').replace(/\p{Mn}/gu, '');
    s = s.toLowerCase().replace(/\./g, '').replace(/-/g, ' ');
    return s.replace(/\s+/g, ' ').trim();
  }

  function cleanTextSpan(s) {
    if (s === null || s === undefined) return null;
    s = s.replace(/\s+/g, ' ').trim();
    s = stripChars(s, ' \t\r\n,;|•-–—');
    return s || null;
  }

  function smartCase(s) {
    s = cleanTextSpan(s);
    if (!s) return null;
    const letters = [...s].filter((c) => ALPHA_STR.test(c));
    const allUpper = letters.length > 0 && letters.every((c) => UPPER_CHAR.test(c));
    if (allUpper) {
      return s.replace(/([\p{L}\p{N}_'’]+)/gu, (p) => {
        const chars = [...p];
        return chars[0].toUpperCase() + chars.slice(1).join('').toLowerCase();
      });
    }
    return s;
  }

  function normalizeStreet(s) {
    s = cleanTextSpan(s);
    if (!s) return null;
    s = s.replace(STREET_PREFIX_RE, '');
    return smartCase(s);
  }

  function normalizeHouseFlat(house, flat) {
    house = cleanTextSpan(house);
    flat = cleanTextSpan(flat);
    if (house) {
      if (!flat) {
        let m = house.match(/^(\d+[A-Za-z]?)\s*[\/\\]\s*(\d+[A-Za-z]?)$/);
        if (m) { house = m[1]; flat = m[2]; }
        else {
          m = house.match(/^(\d+[A-Za-z]?)\s*(?:m\.?|mieszkanie|mieszk\.?|lok\.?|lokal|apt\.?|apartment|#)\s*(\d+[A-Za-z]?)$/i);
          if (m) { house = m[1]; flat = m[2]; }
        }
      }
      if (house && ALPHA_STR.test(house) && cpLen(house) <= 2) house = house.toUpperCase();
      if (flat) flat = flat.trim();
    }
    return [house || null, flat || null];
  }

  function isDigits(s) { return NUM_DIGITS_RE.test(s); }

  function canonicalizePostcode(raw, iso) {
    const s = raw.trim().replace(/\s+/g, ' ').toUpperCase();
    const compact = s.replace(/[\s\-]/g, '');
    if (iso === 'PL' && isDigits(compact) && compact.length === 5) return `${compact.slice(0, 2)}-${compact.slice(2)}`;
    if (iso === 'US' && isDigits(compact)) {
      if (compact.length === 9) return `${compact.slice(0, 5)}-${compact.slice(5)}`;
      return compact;
    }
    if (iso === 'GB' && compact.length >= 5) return `${compact.slice(0, -3)} ${compact.slice(-3)}`;
    if (iso === 'NL' && compact.length === 6) return `${compact.slice(0, 4)} ${compact.slice(4)}`;
    if (['CZ', 'SK', 'SE', 'GR'].includes(iso) && isDigits(compact) && compact.length === 5) return `${compact.slice(0, 3)} ${compact.slice(3)}`;
    if (iso === 'PT' && isDigits(compact) && compact.length === 7) return `${compact.slice(0, 4)}-${compact.slice(4)}`;
    if (iso === 'BR' && isDigits(compact) && compact.length === 8) return `${compact.slice(0, 5)}-${compact.slice(5)}`;
    if (iso === 'CA' && compact.length === 6) return `${compact.slice(0, 3)} ${compact.slice(3)}`;
    if (iso === 'IE' && compact.length === 7) return `${compact.slice(0, 3)} ${compact.slice(3)}`;
    if (iso === 'LT' && isDigits(compact) && compact.length === 5) return `LT-${compact}`;
    if (iso === 'LV' && isDigits(compact) && compact.length === 4) return `LV-${compact}`;
    if (['DE', 'FR', 'ES', 'IT', 'UA', 'FI', 'HR', 'TR', 'EE', 'RO', 'AT', 'CH', 'BE', 'NO', 'DK', 'HU', 'BG', 'AU'].includes(iso)) {
      return isDigits(compact) ? compact : s;
    }
    return s;
  }

  function normalizePostcode(raw, iso) {
    raw = cleanTextSpan(raw);
    if (!raw) return null;
    return canonicalizePostcode(raw, iso);
  }

  function validatePostcode(raw, iso) {
    if (!raw || !iso || !postcodeRe[iso]) return false;
    return postcodeRe[iso].test(raw.trim().toUpperCase());
  }

  function resolveCountry(raw) {
    if (!raw) return null;
    const key = normAlias(raw);
    if (Object.hasOwn(aliasToIso, key)) return aliasToIso[key];
    const up = raw.trim().toUpperCase();
    if (Object.hasOwn(countries, up)) return up;
    if (Object.hasOwn(iso3ToIso2, up)) return iso3ToIso2[up];
    return null;
  }

  function normalizeCountry(raw) {
    if (!raw) return [null, null];
    raw = cleanTextSpan(raw);
    let iso = resolveCountry(raw);
    if (iso === null) {
      const key = normKey(raw);
      let best = null;
      for (const [aliasNorm, cand] of aliasKeys) {
        if (aliasNorm && key.includes(aliasNorm) && cpLen(aliasNorm) >= 3) {
          if (best === null || cpLen(aliasNorm) > cpLen(best[0])) best = [aliasNorm, cand];
        }
      }
      if (best) iso = best[1];
    }
    if (iso === null) return [null, null];
    return [iso, countries[iso].name];
  }

  function normalizeRegion(raw, iso) {
    let s = cleanTextSpan(raw);
    if (!s) return null;
    const key = normKey(s);
    if (iso && countries[iso]) {
      for (const reg of countries[iso].regions) if (normKey(reg) === key) return reg;
    }
    for (const meta of Object.values(countries)) {
      for (const reg of meta.regions) if (normKey(reg) === key) return reg;
    }
    if (cpLen(s) <= 3 && isUpperStr(s)) return s;
    return smartCase(s);
  }

  // ---- country inference --------------------------------------------------
  function inferCountry(city, postcode, phoneE164s, region) {
    let candidates = null;
    if (city) {
      const cityIsos = cityIndex[normKey(city)];
      if (cityIsos) candidates = new Set(cityIsos);
    }
    if (region) {
      const rkey = normKey(region);
      const regionIsos = new Set();
      for (const iso of ALL_ISOS) {
        if (countries[iso].regions.some((r) => normKey(r) === rkey)) regionIsos.add(iso);
      }
      if (regionIsos.size) {
        if (candidates !== null) {
          const both = new Set([...candidates].filter((x) => regionIsos.has(x)));
          candidates = regionIsos.size > 1 ? (both.size ? both : candidates) : regionIsos;
        } else {
          candidates = regionIsos;
        }
      }
    }
    if (postcode) {
      const raw = postcode.trim().toUpperCase();
      let isoMatches = new Set(ALL_ISOS.filter((iso) => validatePostcode(raw, iso)));
      if (!isoMatches.size) {
        isoMatches = new Set(ALL_ISOS.filter((iso) => validatePostcode(canonicalizePostcode(raw, iso), iso)));
      } else if (isDigits(raw)) {
        for (const iso of ALL_ISOS) if (digitsOnly[iso] === raw.length) isoMatches.add(iso);
      }
      if (isoMatches.size) {
        const narrowed = candidates ? new Set([...candidates].filter((x) => isoMatches.has(x))) : isoMatches;
        if (narrowed.size) candidates = narrowed;
        else if (candidates === null) candidates = isoMatches;
      }
    }
    if (candidates && candidates.size === 1) return [...candidates][0];
    if (phoneE164s && phoneE164s.length) {
      const callings = new Set();
      for (const num of phoneE164s) {
        if (typeof num !== 'string' || !num.startsWith('+')) continue;
        const digits = num.slice(1).replace(/\D/g, '');
        for (const len of [3, 2, 1]) {
          const pref = digits.slice(0, len);
          if (pref.length === len && ALL_CALLINGS.has(pref)) { callings.add(pref); break; }
        }
      }
      if (callings.size === 1) {
        const calling = [...callings][0];
        const isos = ALL_ISOS.filter((iso) => countries[iso].calling === calling);
        if (isos.length === 1) return isos[0];
      }
    }
    return null;
  }

  // ---- phone normalization (E.164 approximation) ---------------------------
  function normalizePhone(rawIn, regionHint) {
    const empty = { number: null, raw: rawIn ?? null, countryCode: null, type: null };
    const raw = cleanTextSpan(rawIn);
    if (!raw) return empty;
    let s = raw.replace(/^tel:\s*/i, '').trim();
    if (s.startsWith('00') && s.length > 4) s = '+' + s.slice(2).replace(/^\s+/, '');
    const region = regionHint && Object.hasOwn(countries, regionHint) ? regionHint : null;
    const dense = s.replace(/[\s().\-/]/g, '');
    const digits = dense.replace(/\D/g, '');
    if (dense.startsWith('+') || s.startsWith('+')) {
      let calling = null;
      for (const len of [3, 2, 1]) {
        const pref = digits.slice(0, len);
        if (pref.length === len && ALL_CALLINGS.has(pref)) { calling = pref; break; }
      }
      if (digits.length < 5) return { number: null, raw, countryCode: null, type: null, valid: false };
      if (calling) {
        // libphonenumber drops a national trunk prefix after the country code
        // ("+44 (0)121 ..." -> +44121...); Italy keeps its leading zero.
        let nat = digits.slice(calling.length);
        if (calling !== '39') nat = nat.replace(/^0+/, '');
        return { number: '+' + calling + nat, raw, countryCode: '+' + calling, type: null };
      }
      return { number: '+' + digits, raw, countryCode: null, type: null };
    }
    if (region) {
      const calling = countries[region].calling;
      let nat = digits;
      // national trunk prefix: drop a single leading 0 (Italy keeps it)
      if (nat.startsWith('0') && region !== 'IT' && calling !== '1') nat = nat.replace(/^0+/, '');
      if (nat.length < 5) return { number: null, raw, countryCode: null, type: null, valid: false };
      return { number: '+' + calling + nat, raw, countryCode: '+' + calling, type: null };
    }
    const cleaned = s.replace(/[^\d+]/g, '');
    if (digits.length < 5) return { number: null, raw, countryCode: null, type: null, valid: false };
    return { number: cleaned.replace(/^\+?00/, '+'), raw, countryCode: null, type: null, valid: false };
  }

  // ---- assembly -----------------------------------------------------------
  function joinSpanTexts(spans) {
    if (!spans || !spans.length) return null;
    const sorted = [...spans].sort((a, b) => a.start - b.start);
    return cleanTextSpan(sorted.map((s) => s.text).join(' '));
  }

  function mergeAdjacentSpans(text, spans) {
    spans = [...spans].sort((a, b) => (a.start - b.start) || (a.end - b.end));
    const out = [];
    for (let sp of spans) {
      sp = { ...sp };
      sp.text = text.slice(sp.start, sp.end).trim();
      if (!sp.text || sp.type === 'O') continue;
      if (out.length && out[out.length - 1].type === sp.type) {
        const last = out[out.length - 1];
        const gap = text.slice(last.end, sp.start);
        const ok = sp.type === 'PHONE' ? /^[ \t.\-()]*$/.test(gap) : /^[ \t]+$/.test(gap);
        if (ok) {
          last.end = sp.end;
          last.text = text.slice(last.start, last.end).trim();
          continue;
        }
      }
      out.push(sp);
    }
    return out;
  }

  function jsonOrgNames(text) {
    let src = text.trim();
    const m = src.match(/^<script[^>]*>\s*([\s\S]*?)\s*<\/script>$/i);
    if (m) src = m[1].trim();
    if (!src || (src[0] !== '[' && src[0] !== '{')) return [];
    let data;
    try { data = JSON.parse(src); } catch { return []; }
    const names = new Set();
    const isJsonldDoc = data && typeof data === 'object' && !Array.isArray(data) && ('@context' in data || '@graph' in data);
    const walk = (node, insidePerson = false, isRoot = false) => {
      if (Array.isArray(node)) { for (const item of node) walk(item, insidePerson); return; }
      if (!node || typeof node !== 'object') return;
      const nodeType = String(node['@type'] ?? '').toLowerCase();
      const isPerson = nodeType.includes('person');
      const isOrg = [...ORG_TYPE_HINTS].some((h) => nodeType.includes(h));
      if (typeof node.name === 'string' && !isPerson && !insidePerson) {
        if (isOrg || (isRoot && isJsonldDoc && !('@type' in node))) names.add(node.name.trim());
      }
      for (const [k, v] of Object.entries(node)) {
        if (k === 'name') continue;
        walk(v, insidePerson || isPerson);
      }
    };
    walk(data, false, true);
    return [...names].filter(Boolean);
  }

  function buildAddressClusters(addrSpans, text) {
    const clusters = [];
    let cur = null;
    let prevEnd = 0;
    for (let sp of addrSpans) {
      let t = sp.type;
      if (text) {
        const gap = text.slice(prevEnd, sp.start);
        if (t === 'POSTCODE' && /^\d{1,3}$/.test(sp.text.trim()) && UNIT_CONTEXT_RE.test(gap)) {
          t = 'FLAT'; sp = { ...sp, type: 'FLAT' };
        }
        if (t === 'REGION' && /^\d/.test(sp.text.trim())) {
          t = 'FLAT'; sp = { ...sp, type: 'FLAT' };
        }
        if (cur && t === 'HOUSE' && cur.fields.HOUSE) {
          if (UNIT_CONTEXT_RE.test(gap) || ('STREET' in cur.fields && /^[\s,;/\-º°ª]*$/.test(gap))) {
            t = 'FLAT'; sp = { ...sp, type: 'FLAT' };
          }
        }
        if (t === 'STREET' && cur && !cur.fields.HOUSE && cur.fields.FLAT && cur.fields.FLAT.length) {
          const flats = cur.fields.FLAT;
          const last = flats[flats.length - 1];
          const between = text.slice(last.end, sp.start);
          if (/^[\s,]*$/.test(between)) {
            flats.pop();
            if (!flats.length) delete cur.fields.FLAT;
            last.type = 'HOUSE';
            (cur.fields.HOUSE ||= []).push(last);
          }
        }
      }
      let startNew = cur === null;
      if (cur) {
        const existing = cur.fields;
        if (['STREET', 'HOUSE', 'POSTCODE', 'REGION'].includes(t) && existing[t]) startNew = true;
        if (t === 'FLAT' && existing.FLAT) {
          if (['STREET', 'HOUSE', 'POSTCODE', 'CITY'].some((k) => existing[k])) startNew = true;
        } else if (t === 'CITY' && existing.CITY && ['STREET', 'HOUSE', 'POSTCODE'].some((k) => existing[k])) {
          startNew = true;
        } else if ((t === 'COUNTRY' || t === 'COUNTRY_CODE') && (existing.COUNTRY || existing.COUNTRY_CODE)
          && ['STREET', 'HOUSE', 'POSTCODE'].some((k) => existing[k])) {
          startNew = true;
        }
        if (!startNew && ['STREET', 'HOUSE', 'POSTCODE'].includes(t)) {
          const gap = sp.start - cur.end;
          if (gap > 180 && (existing.CITY || existing.POSTCODE) && cur.complete === true) startNew = true;
        }
      }
      if (startNew) {
        cur = { fields: {}, spans: [], start: sp.start, end: sp.end, complete: false };
        clusters.push(cur);
      }
      cur.spans.push(sp);
      (cur.fields[t] ||= []).push(sp);
      cur.start = Math.min(cur.start, sp.start);
      cur.end = Math.max(cur.end, sp.end);
      if ((cur.fields.POSTCODE && cur.fields.CITY)
        || (cur.fields.STREET && cur.fields.HOUSE && cur.fields.CITY)) cur.complete = true;
      prevEnd = Math.max(prevEnd, sp.end);
    }
    return clusters;
  }

  function buildPersonEntities(nameSpans, text) {
    const entities = [];
    let cur = null;
    for (const sp of nameSpans) {
      if (cur) {
        const gap = text.slice(cur.end, sp.start);
        const sameOrMissing = !(sp.type in cur.types) || sp.type === 'FIRST_NAME';
        if (/^[ \t,]*$/.test(gap) && sameOrMissing && cpLen(gap) <= 4) {
          cur.spans.push(sp);
          cur.types[sp.type] = (cur.types[sp.type] || 0) + 1;
          cur.end = Math.max(cur.end, sp.end);
          continue;
        }
      }
      cur = { spans: [sp], types: { [sp.type]: 1 }, start: sp.start, end: sp.end };
      entities.push(cur);
    }
    for (const e of entities) {
      e.firstName = joinSpanTexts(e.spans.filter((s) => s.type === 'FIRST_NAME'));
      e.lastName = joinSpanTexts(e.spans.filter((s) => s.type === 'LAST_NAME'));
    }
    return entities;
  }

  function distanceToCluster(sp, cl) {
    if (sp.start >= cl.start && sp.end <= cl.end) return 0;
    return Math.min(Math.abs(sp.start - cl.end), Math.abs(cl.start - sp.end));
  }

  function assignNearest(start, end, clusters) {
    let bestI = 0;
    let bestD = null;
    const probe = { start, end };
    for (let i = 0; i < clusters.length; i++) {
      const d = distanceToCluster(probe, clusters[i]);
      if (bestD === null || d < bestD) { bestD = d; bestI = i; }
    }
    return bestI;
  }

  function emptyRecord() {
    const rec = {};
    for (const k of EMPTY_RECORD_FIELDS) rec[k] = k === 'phoneNumbers' ? [] : null;
    return rec;
  }

  function finalizeRecord(rawAddr, phoneSpans, personEntities) {
    const rec = emptyRecord();
    if (personEntities && personEntities.length) {
      let first = null, last = null;
      for (const p of personEntities) {
        if (first === null && p.firstName) first = p.firstName;
        if (last === null && p.lastName) last = p.lastName;
      }
      for (const p of personEntities) {
        if (p.firstName && p.lastName) { first = p.firstName; last = p.lastName; break; }
      }
      rec.firstName = smartCase(first);
      rec.lastName = smartCase(last);
    }
    rawAddr = rawAddr || {};
    const streetRaw = rawAddr.STREET ?? null;
    const houseRaw = rawAddr.HOUSE ?? null;
    const flatRaw = rawAddr.FLAT ?? null;
    let postRaw = rawAddr.POSTCODE ?? null;
    let city = smartCase(rawAddr.CITY ?? null);
    const regionRaw = rawAddr.REGION ?? null;
    const countryRaw = rawAddr.COUNTRY ?? null;
    const countryCodeRaw = rawAddr.COUNTRY_CODE ?? null;

    const street = normalizeStreet(streetRaw);
    let [house, flat] = normalizeHouseFlat(houseRaw, flatRaw);

    let iso = null;
    if (countryRaw) iso = normalizeCountry(countryRaw)[0];
    if (iso === null && countryCodeRaw) iso = normalizeCountry(countryCodeRaw)[0];
    if (iso === null && countryRaw) iso = normalizeCountry(countryCodeRaw || '')[0];
    if (iso === null && countryCodeRaw) iso = normalizeCountry(countryRaw || '')[0];

    let region = null;
    if (city && region === null) {
      const idx = city.lastIndexOf(' ');
      if (idx >= 0) {
        const parts = [city.slice(0, idx), city.slice(idx + 1)];
        if (parts.length === 2 && cpLen(parts[1]) >= 2 && cpLen(parts[1]) <= 3 && ALPHA_STR.test(parts[1])) {
          const code = parts[1].toLowerCase();
          for (const [candIso, meta] of Object.entries(countries)) {
            if (iso && candIso !== iso) continue;
            if (meta.regions.some((r) => r.toLowerCase() === code)) {
              city = parts[0];
              region = parts[1].toUpperCase();
              if (iso === null && cpLen(parts[1]) >= 2) iso = candIso;
              break;
            }
          }
        }
      }
    }
    region = normalizeRegion(regionRaw, iso) || region;

    const prelimPhones = phoneSpans.map((sp) => normalizePhone(sp.text, iso));
    if (iso === null) {
      iso = inferCountry(city, postRaw, prelimPhones.map((p) => p.number).filter(Boolean), region);
    }
    if (iso !== null && regionRaw && regionRaw.trim()) region = normalizeRegion(regionRaw, iso) || region;

    const phoneInfos = phoneSpans.map((sp) => normalizePhone(sp.text, iso));
    if (iso === null) {
      iso = inferCountry(city, postRaw, phoneInfos.map((p) => p.number).filter(Boolean), region);
    }

    if (postRaw && /^\d{1,3}$/.test(postRaw.trim())) {
      if (flat === null) flat = postRaw.trim();
      postRaw = null;
    }
    const postcode = normalizePostcode(postRaw, iso);

    if (street) rec.street = street;
    if (house) rec.house = house;
    if (flat) rec.flat = flat;
    if (postcode) { rec.postCode = postcode; rec.zipCode = postcode; }
    if (city) rec.city = city;
    if (region) rec.region = region;
    if (iso) { rec.countryCode = iso; rec.country = countries[iso].name; }

    const numbers = [];
    for (const info of phoneInfos) {
      const num = info.number;
      if (num && !numbers.includes(num)) numbers.push(num);
    }
    if (numbers.length) {
      rec.phoneNumber = numbers[0];
      rec.phoneNumbers = numbers;
      rec.phoneCountryCode = phoneInfos[0].countryCode ?? null;
      rec.phoneType = phoneInfos[0].type ?? null;
    }

    const hasContent = ['firstName', 'lastName', 'phoneNumber', 'street', 'house', 'flat', 'postCode', 'city', 'region', 'countryCode']
      .some((k) => rec[k] !== null && rec[k] !== '' && !(Array.isArray(rec[k]) && rec[k].length === 0));
    return hasContent ? rec : null;
  }

  function assembleRecords(text, rawSpans) {
    const spans = mergeAdjacentSpans(text, rawSpans || []);
    const addrSpans = spans.filter((s) => ADDR_TYPES.has(s.type));
    const phoneSpans = spans.filter((s) => s.type === 'PHONE');
    let nameSpans = spans.filter((s) => NAME_TYPES.has(s.type));

    const orgNames = jsonOrgNames(text);
    if (orgNames.length && nameSpans.length) {
      const foldedOrg = orgNames.map((n) => n.replace(/\s+/g, ' ').trim().toLowerCase());
      nameSpans = nameSpans.filter((s) => {
        const folded = s.text.replace(/\s+/g, ' ').trim().toLowerCase();
        return !(folded && foldedOrg.some((org) => org.includes(folded)));
      });
    }

    const personEntities = buildPersonEntities(nameSpans, text);
    const clusters = buildAddressClusters(addrSpans, text);
    const records = [];

    if (clusters.length) {
      const phoneAssign = clusters.map(() => []);
      const personAssign = clusters.map(() => []);
      for (const sp of phoneSpans) phoneAssign[assignNearest(sp.start, sp.end, clusters)].push(sp);
      for (const ent of personEntities) personAssign[assignNearest(ent.start, ent.end, clusters)].push(ent);
      for (let i = 0; i < clusters.length; i++) {
        const raw = {};
        for (const t of ['STREET', 'HOUSE', 'FLAT', 'POSTCODE', 'CITY', 'REGION', 'COUNTRY', 'COUNTRY_CODE']) {
          raw[t] = joinSpanTexts(clusters[i].fields[t] || []);
        }
        const rec = finalizeRecord(raw, phoneAssign[i], personAssign[i]);
        if (rec) records.push(rec);
      }
    } else if (personEntities.length) {
      const merged = [];
      for (const ent of personEntities) {
        if (merged.length) {
          const prev = merged[merged.length - 1];
          const gap = ent.start - prev.end;
          const hasPhoneBetween = phoneSpans.some((sp) => prev.end <= sp.start && sp.start < ent.start);
          const adds = (prev.firstName == null && ent.firstName) || (prev.lastName == null && ent.lastName);
          if (!hasPhoneBetween && gap <= 40 && adds && prev._merged == null) {
            prev.firstName = prev.firstName ?? ent.firstName;
            prev.lastName = prev.lastName ?? ent.lastName;
            prev.end = ent.end;
            prev._merged = true;
            continue;
          }
        }
        merged.push(ent);
      }
      const phoneAssign = merged.map(() => []);
      for (const sp of phoneSpans) phoneAssign[assignNearest(sp.start, sp.end, merged)].push(sp);
      for (let i = 0; i < merged.length; i++) {
        const rec = finalizeRecord({}, phoneAssign[i], [merged[i]]);
        if (rec) records.push(rec);
      }
    } else if (phoneSpans.length) {
      const rec = finalizeRecord({}, phoneSpans, []);
      if (rec) records.push(rec);
    }
    return records;
  }

  return { assembleRecords, normKey, normalizePhone };
}
