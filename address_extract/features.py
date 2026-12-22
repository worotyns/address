"""Hashed token features for the tiny feature-based tagger (webxtract-style).

The same deterministic feature extraction is used for training (PyTorch) and
inference (pure NumPy runtime in :mod:`address_extract.tiny`). Everything is
hashed into fixed-size embedding tables; no vocabulary file is needed at runtime.
"""

from __future__ import annotations

import json
import re
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from .countries import ALIAS_TO_ISO, COUNTRIES, POSTCODE_FORMATS
from .tokenization import tokenize_with_offsets
from .vocab import (
    CHUNK_LABELS,
    COMPANY_SUFFIXES,
    COMPANY_WORDS,
    FIELD_LABELS,
    FIRST_NAMES,
    LAST_NAMES,
    STREET_NAMES,
    STREET_PREFIXES,
    TITLES,
)

BUCKET_SIZES = {"word": 24000, "char": 12000, "ctx": 40000, "feat": 6000}

_FOLD_EXTRA = str.maketrans(
    {
        "ł": "l", "Ł": "l", "ø": "o", "Ø": "o", "đ": "d", "Đ": "d", "ð": "d", "Ð": "d",
        "ß": "ss", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe", "ı": "i", "þ": "th",
        "Þ": "th", "ħ": "h", "ħ": "h", "ŧ": "t", "Ŧ": "t",
    }
)

_DIGITS_RE = re.compile(r"\d")
_PHONE_LIKE_RE = re.compile(r"^\+?[\d\s().\-/]{7,}$")
_HOUSE_LIKE_RE = re.compile(r"^\d{1,4}[A-Za-z]?$")
_FLAT_LIKE_RE = re.compile(r"^\d{1,4}[A-Za-z]?/\d{1,3}[A-Za-z]?$")
_DATE_LIKE_RE = re.compile(r"^\d{1,4}[.\-/]\d{1,2}[.\-/]\d{1,2,4}$")
_URL_RE = re.compile(r"^(?:https?://|www\.)", re.IGNORECASE)


def fold(s: str) -> str:
    """Lowercase + strip diacritics + normalize a few non-decomposing letters."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.translate(_FOLD_EXTRA).lower()


def norm_word(tok: str) -> str:
    return _DIGITS_RE.sub("0", fold(tok))


def word_shape(tok: str) -> str:
    out: list[str] = []
    prev = ""
    for ch in tok:
        if ch.isupper():
            c = "X"
        elif ch.islower():
            c = "x"
        elif ch.isdigit():
            c = "d"
        else:
            c = "p"
        if c != prev:
            out.append(c)
            prev = c
    return "".join(out)[:12] or "p"


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def bucket(kind: str, s: str) -> int:
    return _crc(kind + "\x1f" + s) % BUCKET_SIZES[kind] + 1


# ---------------------------------------------------------------------------
# Cached per-token hashed features
# ---------------------------------------------------------------------------

@lru_cache(maxsize=200_000)
def word_id(norm: str) -> int:
    return bucket("word", norm)


@lru_cache(maxsize=200_000)
def char_ngram_ids(norm: str) -> tuple[int, ...]:
    """Hashed character 2/3/4-grams of the (digit-normalized) word."""
    padded = f"<{norm}>"
    n = len(padded)
    out: list[int] = []
    for size in (2, 3, 4):
        if n < size:
            continue
        for i in range(n - size + 1):
            out.append(bucket("char", f"{size}:{padded[i:i + size]}"))
    return tuple(out) if out else (bucket("char", "<empty>"),)


@lru_cache(maxsize=100_000)
def shape_id(shape: str) -> int:
    return bucket("ctx", f"shape:{shape}")


@lru_cache(maxsize=200_000)
def ctx_word_id(offset: int, norm: str) -> int:
    return bucket("ctx", f"{offset}:w:{norm}")


# ---------------------------------------------------------------------------
# Lexicons (built once)
# ---------------------------------------------------------------------------

# JSON / API / form key names -> canonical field (normalized: folded, alnum only)
_JSON_KEY_ALIASES: dict[str, list[str]] = {
    "firstName": ["givenName", "firstName", "first_name", "firstname", "imie", "vorname", "prenom", "nombre"],
    "lastName": ["familyName", "lastName", "last_name", "lastname", "nazwisko", "nachname", "nom", "apellido", "surname"],
    "fullName": ["name", "fullName", "full_name", "fullname", "contactName", "contact_name", "imie_i_nazwisko", "osoba_kontaktowa", "contactPerson"],
    "street": ["streetAddress", "street", "street_address", "ulica", "strasse", "rue", "calle", "via", "straat"],
    "house": ["houseNumber", "house_number", "house", "nr_domu", "buildingNumber", "streetNumber", "hausnummer", "number", "no", "nr"],
    "flat": ["flat", "apartment", "apt", "unit", "suite", "nr_lokalu", "lokal", "lokalu", "wohnung", "appartement", "nr_mieszkania", "mieszkanie"],
    "postcode": ["postalCode", "postCode", "postcode", "zipCode", "zip_code", "zip", "kod_pocztowy", "kodpocztowy", "plz", "code_postal", "codigo_postal", "cap", "psc", "postnummer", "index"],
    "city": ["addressLocality", "city", "locality", "miasto", "miejscowosc", "miejscowość", "ort", "ville", "ciudad", "citta", "plaats", "mesto", "stadt", "town", "commune", "miejscowosc"],
    "region": ["addressRegion", "region", "state", "wojewodztwo", "province", "provincia", "bundesland", "land", "kraj", "rehiyon", "obcina", "oblast"],
    "country": ["addressCountry", "country", "pays", "pais", "paese", "countryName", "panstwo", "staat", "kraj_2"],
    "countryCode": ["countryCode", "country_code", "kod_kraju", "isoCountry", "addressCountryCode", "iso", "kodkraju"],
    "phone": ["telephone", "phone", "phoneNumber", "phone_number", "tel", "telefon", "mobile", "contactPhone", "contact_number", "numer_telefonu"],
}


class _Lexicon:
    __slots__ = (
        "cities", "countries", "region_codes", "regions", "street_prefixes", "street_words",
        "titles", "label_fields", "first_names", "last_names", "company_words",
        "company_suffixes", "units", "pc_regex_by_len", "pc_regex", "pc_pair_regex", "key_map",
    )

    def __init__(self) -> None:
        root = Path(__file__).parent / "data" / "cities.json"
        raw = json.loads(root.read_text(encoding="utf-8"))
        self.cities: set[str] = set()
        for entries in raw.values():
            for e in entries:
                self.cities.add(fold(e["name"]))
                self.cities.add(fold(e["ascii"]))

        self.countries = {fold(a) for a in ALIAS_TO_ISO}
        self.countries |= {iso.lower() for iso in COUNTRIES}
        self.countries |= {m["iso3"].lower() for m in COUNTRIES.values()}

        self.regions: set[str] = set()
        self.region_codes: set[str] = set()
        for meta in COUNTRIES.values():
            for r in meta["regions"]:
                fr = fold(r)
                self.regions.add(fr)
                if len(fr) <= 3:
                    self.region_codes.add(fr)

        self.street_prefixes: set[str] = {"ul", "ulica", "al", "aleja", "os", "osiedle", "pl", "plac",
                                          "ul.", "al.", "os.", "pl."}
        for vals in STREET_PREFIXES.values():
            for v in vals:
                self.street_prefixes.add(fold(v.strip()))

        self.street_words: set[str] = set()
        for vals in STREET_NAMES.values():
            for v in vals:
                for part in v.split():
                    self.street_words.add(fold(part))

        self.titles: set[str] = set()
        for vals in TITLES.values():
            for v in vals:
                self.titles.add(fold(v.rstrip(".")))

        self.label_fields: dict[str, set[str]] = {}
        for field, table in FIELD_LABELS.items():
            for vals in table.values():
                for v in vals:
                    for part in re.split(r"[\s/()]+", fold(v.rstrip(".:"))):
                        part = part.strip(".:")
                        if part:
                            self.label_fields.setdefault(part, set()).add(field)
        for vals in CHUNK_LABELS.values():
            for v in vals:
                for part in re.split(r"[\s/()]+", fold(v.rstrip(".:"))):
                    part = part.strip(".:")
                    if part:
                        self.label_fields.setdefault(part, set()).add("chunk")

        self.first_names = {fold(v) for vals in FIRST_NAMES.values() for v in vals}
        self.last_names = {fold(v) for vals in LAST_NAMES.values() for v in vals}
        self.first_names |= {part for name in list(self.first_names) for part in name.split()}
        self.last_names |= {part for name in list(self.last_names) for part in name.split()}
        self.company_words = {
            fold(v) for vals in COMPANY_WORDS.values() for v in vals
        }
        self.company_suffixes = {
            fold(v.rstrip(".")) for vals in COMPANY_SUFFIXES.values() for v in vals
        } | {"sp", "z", "o", "oo", "sa", "ltd", "llc", "inc", "gmbh", "ag", "kg", "sarl", "sas", "srl", "bv", "ab"}

        self.units = {"apt", "apartment", "suite", "ste", "unit", "flat", "#", "lokal", "mieszkanie",
                      "mieszk", "m", "lok", "pok", "office", "oficina", "appt", "appartement",
                      "wohnung", "whg", "офіс", "офис", "кв", "biuro", "sala", "room", "zimmer",
                      "büro", "ap", "nr"}

        self.pc_regex: dict[str, re.Pattern[str]] = {
            iso: re.compile(rx, re.IGNORECASE) for iso, (_, rx) in POSTCODE_FORMATS.items()
        }
        by_len: dict[int, list[str]] = {}
        # compile a second variant without ^$ for pairing via length lists
        for iso, (_, rx) in POSTCODE_FORMATS.items():
            # rough possible length range from format description is unreliable; try all
            pass
        # pair regexes: "outward inward"
        self.pc_regex_by_len = by_len
        self.pc_pair_regex: dict[str, re.Pattern[str]] = {
            "GB": re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s\d[A-Z]{2}$", re.IGNORECASE),
            "NL": re.compile(r"^\d{4}\s[A-Z]{2}$", re.IGNORECASE),
            "CA": re.compile(r"^[A-Z]\d[A-Z]\s\d[A-Z]\d$", re.IGNORECASE),
            "IE": re.compile(r"^[A-Z]\d{2}\s[A-Z0-9]{4}$", re.IGNORECASE),
            "CZ": re.compile(r"^\d{3}\s\d{2}$"),
            "SK": re.compile(r"^\d{3}\s\d{2}$"),
            "SE": re.compile(r"^\d{3}\s\d{2}$"),
            "GR": re.compile(r"^\d{3}\s\d{2}$"),
            "LV": re.compile(r"^LV\s?\d{4}$", re.IGNORECASE),
        }

        # key phrase -> canonical field, e.g. "kod pocztowy" / "postalCode" -> postcode
        def _key_norm(s: str) -> str:
            return re.sub(r"[^a-z0-9]", "", fold(s))

        key_map: dict[str, str] = {}
        for field, table in FIELD_LABELS.items():
            canonical = {"postcode": "postcode"}.get(field, field)
            for vals in table.values():
                for v in vals:
                    kn = _key_norm(v)
                    if kn:
                        key_map.setdefault(kn, canonical)
        for field, keys in _JSON_KEY_ALIASES.items():
            for k in keys:
                kn = _key_norm(k)
                if kn:
                    key_map.setdefault(kn, field)
        # length-1/2 short aliases are too risky unless explicit; keep "nr","no","zip","cap","psc","iso"
        self.key_map = key_map


_LEX: _Lexicon | None = None


def lexicon() -> _Lexicon:
    global _LEX
    if _LEX is None:
        _LEX = _Lexicon()
    return _LEX


# ---------------------------------------------------------------------------
# Per-token categorical features (cached)
# ---------------------------------------------------------------------------

_LEN_BUCKETS = ((1, "1"), (2, "2"), (3, "3"), (4, "4"), (5, "5"), (8, "6-8"), (12, "9-12"))


def _len_bucket(n: int) -> str:
    for limit, name in _LEN_BUCKETS:
        if n <= limit:
            return name
    return "13+"


@lru_cache(maxsize=200_000)
def _postcode_matches(tok_upper: str) -> tuple[str, ...]:
    if not (any(c.isdigit() for c in tok_upper) and 4 <= len(tok_upper) <= 10):
        return ()
    lex = lexicon()
    return tuple(iso for iso, rx in lex.pc_regex.items() if rx.fullmatch(tok_upper))


@lru_cache(maxsize=300_000)
def token_feature_strings(tok: str) -> tuple[str, ...]:
    """Context-free categorical features for a single token."""
    lex = lexicon()
    f = fold(tok)
    nw = norm_word(tok)
    shape = word_shape(tok)
    feats: list[str] = [f"shape:{shape}", f"len:{_len_bucket(len(nw))}"]

    has_digit = any(c.isdigit() for c in tok)
    has_alpha = any(c.isalpha() for c in tok)
    letters = [c for c in tok if c.isalpha()]
    if has_digit and not has_alpha:
        feats.append("only_digits")
    elif has_alpha and not has_digit:
        feats.append("only_alpha")
    elif has_alpha and has_digit:
        feats.append("alnum")
    if letters and all(c.isupper() for c in letters):
        feats.append("all_upper")
    elif tok[:1].isupper() and any(c.islower() for c in tok):
        feats.append("title_or_cap")
    if any(c in tok for c in "@"):
        feats.append("has_at")
    if "." in tok:
        feats.append("has_dot")
    if "/" in tok:
        feats.append("has_slash")
    if "-" in tok:
        feats.append("has_dash")
    if "+" in tok:
        feats.append("has_plus")
    if first := tok[:1]:
        if first == "+":
            feats.append("starts_plus")
        elif first.isdigit():
            feats.append("starts_digit")
        elif first.isupper():
            feats.append("starts_upper")
        elif first.islower():
            feats.append("starts_lower")

    # numeric / pattern shapes
    if _PHONE_LIKE_RE.match(tok):
        digits = sum(c.isdigit() for c in tok)
        if digits >= 7:
            feats.append("phone_like")
            if tok.startswith("+") or tok.startswith("00"):
                feats.append("phone_intl")
    if _HOUSE_LIKE_RE.match(tok):
        feats.append("house_like")
        if len(tok) == 4 and tok[:2] in {"19", "20"} and tok.isdigit():
            feats.append("year_like")
    if _FLAT_LIKE_RE.match(tok):
        feats.append("flat_like")
    if _DATE_LIKE_RE.match(tok):
        feats.append("date_like")
    if _URL_RE.match(tok):
        feats.append("url_like")

    pcs = _postcode_matches(tok.upper())
    if pcs:
        if len(pcs) == 1:
            feats.append(f"pc:{pcs[0]}")
        else:
            feats.append("pc:any")
            # common 5-digit family
            if len(feats) < 40:
                for iso in pcs[:6]:
                    feats.append(f"pc_amb:{iso}")

    # lexicons
    if f in lex.countries:
        feats.append("is_country")
    if f in lex.regions or f in lex.region_codes:
        feats.append("is_region")
    if f in lex.cities:
        feats.append("is_city")
    if f in lex.street_prefixes:
        feats.append("is_street_prefix")
    if f in lex.street_words:
        feats.append("is_street_word")
    if f in lex.titles:
        feats.append("is_title")
    if f in lex.first_names:
        feats.append("is_first_name")
    if f in lex.last_names:
        feats.append("is_last_name")
    if f in lex.company_words:
        feats.append("is_company_word")
    if f in lex.company_suffixes:
        feats.append("is_company_suffix")
    if f in lex.units:
        feats.append("is_unit_word")
    for field in lex.label_fields.get(f, ()):  # label words like "tel", "ulica", "zip", "name"
        feats.append(f"label:{field}")
    return tuple(feats)


_KEY_LOOKBACK_RE = re.compile(r"([\wÀ-ÿА-яІіЇїЄє'\-\/ ]{1,60}?)\s*$")
_KEY_NORM_RE = re.compile(r"[^a-z0-9]")


@lru_cache(maxsize=100_000)
def _classify_key(phrase: str) -> str | None:
    """Map a raw key phrase found before ':'/'=' to a canonical field name."""
    kn = _KEY_NORM_RE.sub("", fold(phrase))
    if not kn:
        return None
    km = lexicon().key_map
    if kn in km:
        return km[kn]
    # try the last 1-2 words only ("adres: ul. ...", "contact phone number")
    words = [w for w in re.split(r"[\s_\-]+", fold(phrase)) if w]
    for take in (2, 3):
        if len(words) >= take:
            cand = "".join(words[-take:])
            if cand in km:
                return km[cand]
    # camelCase compounds already folded to one word: try suffix matching on a few fields
    for field, keys in _JSON_KEY_ALIASES.items():
        for k in keys:
            kk = _KEY_NORM_RE.sub("", fold(k))
            if len(kk) >= 5 and (kn.endswith(kk) or kn == kk):
                return field
    return None


def _key_feature(text: str, token_start: int) -> str | None:
    """If the token sits in the value of a ``key: value`` / ``"key": "value"`` pair, return its field.

    Looks back up to 80 chars. Works through JSON quotes/colons (so ``"houseNumber": "87"``
    tells the model the value is a house number) and through multi-token values on the
    same line (``Imię: Jan Kowalski``).
    """
    seg = text[max(0, token_start - 80) : token_start]
    p_colon = seg.rfind(":")
    p_eq = seg.rfind("=")
    pos = max(p_colon, p_eq)
    if pos < 0:
        return None
    after = seg[pos + 1 :]
    if after.strip() and ("\n" in after or ";" in after or "|" in after):
        return None
    if "\n" in after and after.count("\n") > 2:
        return None
    if any(c in after for c in "{}[]"):
        return None
    if after.count('"') > 1:
        return None
    if after.count("'") > 1:
        return None
    stripped = after.lstrip()
    if stripped[:1] in {",", ":"}:
        return None
    before = seg[:pos].rstrip()
    # JSON keys are quoted: `"postalCode":` -> strip the closing quote
    if before.endswith(('"', "'")):
        before = before[:-1].rstrip()
    # before must contain the key: letters (any script), limited punctuation
    m = _KEY_LOOKBACK_RE.search(before)
    if not m:
        return None
    phrase = m.group(1).strip().strip("\"'")
    if not phrase or len(phrase) > 40:
        return None
    return _classify_key(phrase)


# ---------------------------------------------------------------------------
# Sequence features
# ---------------------------------------------------------------------------

def extract_features(
    text: str,
    tokens: Sequence[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    """Return hashed feature ids for every token of ``text``.

    Keys:
      - ``word``: list[int] length n (single word id per token)
      - ``char``: list[list[int]] char-ngram ids per token (mean-pooled)
      - ``ctx``:  list[list[int]] neighbour word/shape ids (summed)
      - ``feat``: list[list[int]] categorical feature ids (summed)
    """
    if tokens is None:
        tokens = tokenize_with_offsets(text)
    n = len(tokens)
    if n == 0:
        return {"word": [], "char": [], "ctx": [], "feat": []}

    raws = [t[0] for t in tokens]
    norms = [norm_word(t) for t in raws]
    shapes = [word_shape(t) for t in raws]
    lex = lexicon()

    word_feats: list[int] = []
    char_feats: list[list[int]] = []
    ctx_feats: list[list[int]] = []
    cat_feats: list[list[int]] = []

    # precompute postcode pairs ("SW1A 1AA")
    pair_hits: list[tuple[str, ...] | None] = [None] * n
    if n > 1:
        for i in range(n - 1):
            a, b = raws[i], raws[i + 1]
            if not (a[:1].isalnum() and b[:1].isalnum()):
                continue
            if not (any(c.isdigit() for c in a + b)):
                continue
            pair = f"{a} {b}"
            hits = [iso for iso, rx in lex.pc_pair_regex.items() if rx.fullmatch(pair)]
            if hits:
                pair_hits[i] = tuple(hits)
                pair_hits[i + 1] = tuple(hits)

    prev_end = 0
    for i, (tok, start, end) in enumerate(tokens):
        nw = norms[i]
        word_feats.append(word_id(nw))
        char_feats.append(list(char_ngram_ids(nw)))

        ctx: list[int] = []
        for off in (-2, -1, 1, 2):
            j = i + off
            if 0 <= j < n:
                ctx.append(ctx_word_id(off, norms[j]))
                ctx.append(shape_id(shapes[j]))
        ctx_feats.append(ctx)

        gap = text[prev_end:start]
        prev_end = end

        strings = list(token_feature_strings(tok))
        if i == 0:
            strings.append("gap:start")
        elif "\n" in gap:
            strings.append("gap:nl")
            if gap.count("\n") > 1:
                strings.append("gap:blank_line")
        elif "\t" in gap:
            strings.append("gap:tab")
        elif gap == "":
            strings.append("gap:none")
        else:
            strings.append("gap:space")
        if i == n - 1:
            strings.append("pos:last")
        elif i == 0:
            strings.append("pos:first")

        hits = pair_hits[i]
        if hits is not None:
            if len(hits) == 1:
                strings.append(f"pc_pair:{hits[0]}")
            else:
                strings.append("pc_pair:any")

        # key: value context ("postalCode": "31-001", "Imię: Jan", "Tel. 601...")
        key_field = _key_feature(text, start)
        if key_field is not None:
            strings.append(f"key:{key_field}")

        # unit keyword right before the number ("m. 5", "lok. 12", "Suite 200")
        if i > 0:
            prev_f = fold(raws[i - 1]).strip(".")
            if prev_f in lex.units:
                strings.append("prev_unit")
            if prev_f in {"nr", "no", "number", "numer", "domu", "house", "hausnummer"}:
                strings.append("prev_house_kw")

        cat_feats.append([bucket("feat", s) for s in strings])

    return {"word": word_feats, "char": char_feats, "ctx": ctx_feats, "feat": cat_feats}
