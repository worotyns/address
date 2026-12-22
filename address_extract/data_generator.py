"""Synthetic multilingual dataset generator for teleaddress extraction.

Generates arbitrary-text examples (free text, forms, JSON / JSON-LD, mixed, and
negative examples) with char-level entity spans. Structures and field orders are
deliberately shuffled so the model does not rely on a fixed layout.
"""

from __future__ import annotations

import json
import random
import re
import string
import unicodedata
from pathlib import Path
from typing import Any

import phonenumbers

from .countries import (
    COUNTRIES,
    generate_postcode,
    resolve_country,
)
from .tokenization import spans_to_word_labels
from .vocab import (
    CHUNK_LABELS,
    COMPANY_SUFFIXES,
    COMPANY_WORDS,
    EN_STREET_SUFFIXES,
    FIELD_LABELS,
    FIRST_NAMES,
    LAST_NAMES,
    NOISE_TEMPLATES,
    STREET_NAMES,
    STREET_PREFIXES,
    STREET_SUFFIXES,
    TITLES,
    labels_for,
)

DATA_DIR = Path(__file__).parent / "data"
CITIES = json.loads((DATA_DIR / "cities.json").read_text(encoding="utf-8"))

# Country sampling weights
_ISO_WEIGHTS = {
    "PL": 14, "US": 11, "GB": 9, "DE": 10, "FR": 8, "ES": 7, "IT": 7,
    "NL": 5, "CZ": 4, "UA": 5, "AT": 2, "CH": 2, "SE": 2, "NO": 1,
    "DK": 1, "FI": 1, "PT": 2, "BR": 2, "SK": 1, "HU": 1, "RO": 1,
    "BE": 2, "IE": 1, "HR": 1, "BG": 1, "LT": 1, "LV": 1, "EE": 1,
    "GR": 1, "TR": 2, "CA": 3, "AU": 2,
}
_ISOS = list(_ISO_WEIGHTS.keys())
_ISO_CUM = []
_acc = 0
for _i in _ISOS:
    _acc += _ISO_WEIGHTS[_i]
    _ISO_CUM.append(_acc)

LABEL_LANGS = ["pl", "en", "de", "fr", "es", "it", "nl", "cs", "uk", "pt", "sv", "tr", "ro", "el"]
MAJOR_LABEL_LANGS = ["pl", "en", "de", "fr", "es", "it"]

STREET_WORD_SAFE = re.compile(r"[^A-Za-zÀ-ÿ0-9]")


def _pick_iso(rng: random.Random) -> str:
    x = rng.random() * _acc
    for iso, cum in zip(_ISOS, _ISO_CUM):
        if x <= cum:
            return iso
    return "PL"


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


def _maybe_case(s: str, rng: random.Random, upper_p: float = 0.08, lower_p: float = 0.05) -> str:
    r = rng.random()
    if r < upper_p:
        return s.upper()
    if r < upper_p + lower_p:
        return s.lower()
    return s


def _pick_label_lang(rng: random.Random, native: str) -> str:
    r = rng.random()
    if r < 0.45:
        return native
    if r < 0.80:
        return "en"
    return rng.choice(MAJOR_LABEL_LANGS)


class LabeledText:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[tuple[int, int, str]] = []
        self._len = 0

    def add(self, text: str, label: str | None = None) -> "LabeledText":
        if not text:
            return self
        start = self._len
        self.parts.append(text)
        self._len += len(text)
        if label:
            stripped_l = text.lstrip()
            stripped_r = text.rstrip()
            if stripped_l:
                lead = len(text) - len(stripped_l)
                trail = len(text) - len(stripped_r)
                a = start + lead
                b = start + len(text) - trail
                if b > a:
                    self.spans.append((a, b, label))
        return self

    def add_parts(self, parts: list[tuple[str, str | None]]) -> "LabeledText":
        for text, label in parts:
            self.add(text, label)
        return self

    def append(self, other: "LabeledText") -> "LabeledText":
        off = self._len
        for p in other.parts:
            self.parts.append(p)
        self._len += other._len
        for a, b, lab in other.spans:
            self.spans.append((a + off, b + off, lab))
        return self

    @property
    def text(self) -> str:
        return "".join(self.parts)


# ---------------------------------------------------------------------------
# Primitive generators
# ---------------------------------------------------------------------------

def _pick_city(rng: random.Random, iso: str) -> str:
    entries = CITIES[iso]
    # bias toward well-known cities (front of list) but keep tail for variety
    idx = int((rng.random() ** 2) * len(entries))
    entry = entries[idx]
    name = entry["name"]
    if rng.random() < 0.22:
        name = entry["ascii"]
    if rng.random() < 0.06:
        name = _strip_accents(name)
    return _maybe_case(name, rng, 0.06, 0.04)


def _synthetic_word(rng: random.Random, lang: str, iso: str) -> str:
    if rng.random() < 0.5 and lang in LAST_NAMES:
        return rng.choice(LAST_NAMES[lang])
    if rng.random() < 0.5 and lang in STREET_NAMES:
        n = rng.choice(STREET_NAMES[lang])
        return n.split()[0]
    pool = STREET_NAMES.get("en", ["Oak"]) if lang not in STREET_NAMES else STREET_NAMES[lang]
    return rng.choice(pool).split()[0]


def gen_street(rng: random.Random, iso: str) -> tuple[str, list[tuple[str, str | None]]]:
    """Return (street_value_without_abbrev_prefix, inline_parts)."""
    meta = COUNTRIES[iso]
    lang = meta["lang"]
    style = meta["style"]
    names = STREET_NAMES.get(lang) or STREET_NAMES["en"]

    if style == "us":
        if rng.random() < 0.25:
            base = rng.choice(LAST_NAMES.get(lang, LAST_NAMES["en"]))
        elif rng.random() < 0.15:
            base = rng.choice(["St. Mary's", "St. John's", "King's", "Queen's", "Victoria's"])
        else:
            base = rng.choice(names)
        if rng.random() < 0.18:
            base = f"{base} {rng.choice(['Heights', 'Gardens', 'Park', 'Woods', 'Village'])}"
        value = base
        if rng.random() < 0.35:
            value = f"{rng.choice(['N', 'S', 'E', 'W', 'North', 'South', 'East', 'West'])} {base}"
        value = f"{value} {rng.choice(EN_STREET_SUFFIXES)}"
        if rng.random() < 0.05:
            value = _strip_accents(value)
        return value, [(value, "STREET")]

    if style in {"de", "nl", "hu"}:
        suffix_list = STREET_SUFFIXES.get(lang)
        if lang in {"sv", "no", "da", "fi"} or suffix_list is None:
            # names in these languages are already complete street names
            value = rng.choice(names)
            if rng.random() < 0.25:
                root = _synthetic_word(rng, lang, iso)
                suf = (suffix_list or ["gatan"])[0]
                value = root + (suf if lang in {"sv", "no", "da"} else " " + suf)
            return value, [(value, "STREET")]
        stem = _synthetic_word(rng, lang, iso) if rng.random() < 0.30 else rng.choice(names)
        suffix = rng.choice(suffix_list)
        if lang in {"hu", "hr", "lt", "lv", "et"}:
            value = f"{stem} {suffix}"
        else:
            value = f"{stem}{suffix}"
        if rng.random() < 0.05:
            value = _strip_accents(value)
        return value, [(value, "STREET")]

    if style in {"pl", "cz", "sk"}:
        prefixes = STREET_PREFIXES.get(lang, ["ul."])
        prefix = rng.choice(prefixes + ["", "", ""])
        if rng.random() < 0.25:
            value = _synthetic_word(rng, lang, iso)
        else:
            value = rng.choice(names)
        if rng.random() < 0.06:
            value = _strip_accents(value)
        parts: list[tuple[str, str | None]] = []
        if prefix:
            parts.append((prefix + " ", None))
        parts.append((value, "STREET"))
        return value, parts

    if style == "ua":
        prefixes = STREET_PREFIXES.get(lang, ["вул."])
        prefix = rng.choice(prefixes + ["", ""])
        if rng.random() < 0.25:
            value = _synthetic_word(rng, lang, iso)
        else:
            value = rng.choice(names)
        parts = []
        if prefix:
            parts.append((prefix + " ", None))
        parts.append((value, "STREET"))
        return value, parts

    # fr / es / it / pt / ro / tr / bg / el style prefix types included in value
    if lang in {"ro", "tr", "bg", "el"} and lang not in STREET_PREFIXES:
        prefix = ""
    else:
        prefixes = STREET_PREFIXES.get(lang) or ["Rue"]
        prefix = rng.choice(prefixes)
    if rng.random() < 0.25:
        name = _synthetic_word(rng, lang, iso)
    else:
        name = rng.choice(names)
    if prefix:
        value = f"{prefix} {name}"
        if rng.random() < 0.25:
            value = value[0].upper() + value[1:]
    else:
        value = name
    if rng.random() < 0.06:
        value = _strip_accents(value)
    return value, [(value, "STREET")]


def gen_house_flat(
    rng: random.Random, iso: str
) -> dict[str, Any]:
    meta = COUNTRIES[iso]
    style = meta["style"]
    max_num = 9999 if style == "us" else 300
    number = str(rng.randint(1, max_num))
    if rng.random() < 0.22:
        number += rng.choice("ABCDEF")
    if rng.random() < 0.04:
        lo = rng.randint(1, 90)
        number = f"{lo}-{lo + rng.randint(1, 3)}"

    has_flat = rng.random() < 0.35
    flat = None
    if has_flat:
        flat = str(rng.randint(1, 50))
        if rng.random() < 0.25:
            flat += rng.choice("ABC")

    if style == "us":
        return {
            "house": number,
            "flat": flat,
            "house_inline": [(number, "HOUSE")],
            "flat_suffix": (
                [(f"{rng.choice(['Apt', 'Suite', 'Unit', 'Flat', 'Ste'])} ", None), (flat, "FLAT")]
                if flat
                else []
            ),
        }

    if flat is None:
        return {
            "house": number,
            "flat": None,
            "house_inline": [(number, "HOUSE")],
            "flat_suffix": [],
        }

    r = rng.random()
    if r < 0.40:
        # combined house/flat token, e.g. 12/3
        return {
            "house": number,
            "flat": flat,
            "house_inline": [(f"{number}/{flat}", "HOUSE")],
            "flat_suffix": [],
            "combined": True,
        }
    kw = rng.choice(["m.", "m", "lok.", "lokal", "apt", "apt.", "nr lok.", "#"])
    if kw == "#":
        house_inline = [(number, "HOUSE"), (" #", None), (flat, "FLAT")]
    else:
        house_inline = [(number, "HOUSE"), (f" {kw} ", None), (flat, "FLAT")]
    return {
        "house": number,
        "flat": flat,
        "house_inline": house_inline,
        "flat_suffix": [],
    }


def make_address(rng: random.Random, iso: str, partial: bool = True) -> dict[str, Any]:
    meta = COUNTRIES[iso]
    style = meta["style"]
    city = _pick_city(rng, iso)
    postcode = generate_postcode(iso, rng)
    street, street_inline = gen_street(rng, iso)
    hf = gen_house_flat(rng, iso)
    region = rng.choice(meta["regions"])
    if rng.random() < 0.06:
        region = _strip_accents(region)
    region = _maybe_case(region, rng, 0.08, 0.04)

    has_street = True
    has_postcode = True
    has_city = True
    has_region = rng.random() < (0.75 if style == "us" else 0.28)
    has_flat = hf["flat"] is not None
    has_country = rng.random() < 0.72
    use_country_code = rng.random() < 0.30

    if partial:
        r = rng.random()
        if r < 0.08:
            has_street = False
            has_flat = False
            if rng.random() < 0.5:
                has_postcode = False
        elif r < 0.16:
            has_postcode = False
        if rng.random() < 0.07:
            has_city = False
        if not has_street and not has_postcode and not has_city:
            has_city = True
        if not has_street and not has_postcode:
            has_postcode = True

    # country alias for display
    aliases = [a for a in meta["aliases"] if a != iso and a != meta["iso3"]]
    country_name = rng.choice(aliases) if aliases else meta["name"]
    country_name = _maybe_case(country_name, rng, 0.05, 0.05)
    code_display = rng.choice([iso, iso, meta["iso3"], iso.lower()])
    if iso == "GB" and rng.random() < 0.3:
        code_display = "UK"

    return {
        "iso": iso,
        "style": style,
        "lang": meta["lang"],
        "has_street": has_street,
        "has_postcode": has_postcode,
        "has_city": has_city,
        "has_region": has_region,
        "has_flat": has_flat,
        "has_country": has_country,
        "use_country_code": use_country_code,
        "fields": {
            "street": street if has_street else None,
            "house": hf["house"] if has_street else None,
            "flat": hf["flat"] if (has_street and has_flat) else None,
            "postCode": postcode if has_postcode else None,
            "city": city if has_city else None,
            "region": region if has_region else None,
            "country": meta["name"] if has_country else None,
            "countryCode": iso if has_country else None,
        },
        "street_inline": street_inline if has_street else [],
        "house_inline": hf["house_inline"] if has_street else [],
        "flat_suffix": hf["flat_suffix"] if (has_street and has_flat) else [],
        "postcode": postcode,
        "city": city,
        "region": region,
        "country_name": country_name,
        "country_code_display": code_display,
    }


def addr_block_parts(addr: dict[str, Any], rng: random.Random) -> list[tuple[str, str | None]]:
    """Street + house (+ flat) block."""
    if not addr["has_street"]:
        return []
    if addr["style"] == "us":
        # GB/IE/AU/CA sometimes use "street + number" ("Baker Street 221B") and
        # "Unit 5, 12 High Street" forms.
        if addr["iso"] in {"GB", "IE", "AU", "CA"} and rng.random() < 0.45:
            if addr["has_flat"] and rng.random() < 0.55:
                unit_word = rng.choice(["Unit", "Flat", "Apartment", "Apt", "Suite"])
                return (
                    [(unit_word + " ", None), (addr["fields"]["flat"], "FLAT"), (", ", None)]
                    + list(addr["house_inline"])
                    + [(" ", None)]
                    + addr["street_inline"]
                )
            out = (
                list(addr["street_inline"])
                + [(" ", None)]
                + list(addr["house_inline"])
            )
            if addr["flat_suffix"]:
                out += [(", ", None)] + list(addr["flat_suffix"])
            return out
        parts: list[tuple[str, str | None]] = list(addr["house_inline"])
        parts.append((" ", None))
        parts += addr["street_inline"]
        if addr["flat_suffix"]:
            parts += [(", ", None)] + list(addr["flat_suffix"])
        return parts
    parts = list(addr["street_inline"])
    parts.append((" ", None))
    parts += addr["house_inline"]
    return parts


def _city_post_parts(addr: dict[str, Any], rng: random.Random) -> list[tuple[str, str | None]]:
    if not addr["has_city"] and not addr["has_postcode"]:
        return []
    meta = COUNTRIES[addr["iso"]]
    style = addr["style"]
    parts: list[tuple[str, str | None]] = []
    if addr["has_city"] and addr["has_postcode"]:
        invert = rng.random() < (0.06 if meta["post_before_city"] else 0.05)
        post_first = meta["post_before_city"] != invert
        if style == "us":
            # city [ , region] postcode
            parts.append((addr["city"], "CITY"))
            if addr["has_region"] and addr["iso"] in {"US", "CA", "AU"}:
                parts += [(", ", None), (addr["region"], "REGION")]
            parts += [(" ", None), (addr["postcode"], "POSTCODE")]
        elif post_first:
            parts += [(addr["postcode"], "POSTCODE"), (" ", None), (addr["city"], "CITY")]
        else:
            parts += [(addr["city"], "CITY"), (" ", None), (addr["postcode"], "POSTCODE")]
    elif addr["has_postcode"]:
        parts.append((addr["postcode"], "POSTCODE"))
    else:
        parts.append((addr["city"], "CITY"))
    return parts


def inline_address_parts(
    addr: dict[str, Any],
    rng: random.Random,
    allow_country_start: bool = True,
    allow_newlines: bool = True,
) -> list[tuple[str, str | None]]:
    """Render an address inline (possibly with newlines / varied separators)."""
    street = addr_block_parts(addr, rng)
    cp = _city_post_parts(addr, rng)
    country: list[tuple[str, str | None]] = []
    if addr["has_country"]:
        if addr["use_country_code"]:
            country = [(addr["country_code_display"], "COUNTRY_CODE")]
        else:
            country = [(addr["country_name"], "COUNTRY")]

    style = addr["style"]
    groups: list[list[tuple[str, str | None]]] = []
    if street:
        groups.append(street)
    inline_region = (
        addr["has_region"]
        and style not in {"us"}
        and addr["iso"] not in {"US", "CA", "AU"}
    )
    if inline_region and rng.random() < 0.5:
        reg = [(addr["region"], "REGION")]
        if rng.random() < 0.5:
            groups.append(reg)
            if cp:
                groups.append(cp)
        else:
            if cp:
                groups.append(cp)
            groups.append(reg)
    else:
        if cp:
            groups.append(cp)
    if country:
        groups.append(country)
    if not groups:
        return []
    if allow_country_start and country and len(groups) > 1 and rng.random() < 0.08:
        groups = [country] + groups[:-1]

    p_nl = rng.random()
    if allow_newlines and p_nl < 0.22:
        sep = "\n"
    elif p_nl < 0.30:
        sep = " • "
    elif p_nl < 0.34:
        sep = " | "
    elif p_nl < 0.38:
        sep = "; "
    else:
        sep = ", "
    parts: list[tuple[str, str | None]] = []
    for i, g in enumerate(groups):
        if i:
            parts.append((sep, None))
        parts += g
    return parts


def street_line_parts(addr: dict[str, Any], rng: random.Random) -> list[tuple[str, str | None]]:
    """Street + house + flat only (for JSON-LD streetAddress)."""
    return addr_block_parts(addr, rng)


def gen_person(rng: random.Random, iso: str) -> dict[str, Any]:
    lang = COUNTRIES[iso]["lang"]
    flu = FIRST_NAMES.get(lang) or FIRST_NAMES["en"]
    llu = LAST_NAMES.get(lang) or LAST_NAMES["en"]
    first = rng.choice(flu)
    last = rng.choice(llu)
    if rng.random() < 0.08:
        first = f"{first} {rng.choice(flu)}"
    if rng.random() < 0.04:
        first = first.replace(" ", "-")
    if rng.random() < 0.10 and lang != "en":
        first = _strip_accents(first)
        last = _strip_accents(last)
    first = _maybe_case(first, rng, 0.06, 0.03)
    last = _maybe_case(last, rng, 0.06, 0.03)
    title = rng.choice(TITLES.get(lang, TITLES["en"])) if rng.random() < 0.25 else None
    return {
        "firstName": first,
        "lastName": last,
        "title": title,
        "reverse_full": rng.random() < 0.08,
    }


def person_full_parts(person: dict[str, Any], rng: random.Random) -> list[tuple[str, str | None]]:
    parts: list[tuple[str, str | None]] = []
    if person.get("title"):
        parts += [(person["title"] + " ", None)]
    if person.get("reverse_full"):
        parts += [(person["lastName"], "LAST_NAME"), (", ", None), (person["firstName"], "FIRST_NAME")]
    else:
        parts += [(person["firstName"], "FIRST_NAME"), (" ", None), (person["lastName"], "LAST_NAME")]
    return parts


def _mutate_national(digits: str, rng: random.Random) -> str:
    if len(digits) < 6:
        return digits
    keep = rng.randint(2, min(4, len(digits) - 3))
    tail_len = rng.randint(3, min(6, len(digits) - keep))
    tail = "".join(rng.choice(string.digits) for _ in range(tail_len))
    return digits[: len(digits) - tail_len] + tail


def gen_phone(rng: random.Random, iso: str) -> dict[str, Any]:
    meta = COUNTRIES[iso]
    region = iso
    ptype = rng.choice([
        phonenumbers.PhoneNumberType.FIXED_LINE,
        phonenumbers.PhoneNumberType.MOBILE,
        phonenumbers.PhoneNumberType.FIXED_LINE,
    ])
    try:
        ex = phonenumbers.example_number_for_type(region, ptype)
    except Exception:
        ex = None
    if ex is None:
        ex = phonenumbers.example_number_for_type(region, phonenumbers.PhoneNumberType.FIXED_LINE)
    if ex is None:
        ex = phonenumbers.example_number_for_type(region, phonenumbers.PhoneNumberType.MOBILE)
    if ex is None:
        digits = "".join(rng.choice(string.digits) for _ in range(9))
        num = phonenumbers.parse(digits, region)
    else:
        nat = phonenumbers.national_significant_number(ex)
        nat = _mutate_national(nat, rng)
        num = phonenumbers.PhoneNumber()
        num.country_code = ex.country_code
        num.national_number = int(nat)

    style = rng.random()
    pieces: list[tuple[str, str | None]] = []
    if style < 0.30:
        raw = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
    elif style < 0.55:
        raw = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.NATIONAL)
    elif style < 0.67:
        raw = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
    elif style < 0.74:
        raw = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.RFC3966)
        if raw.startswith("tel:"):
            pieces.append(("tel:", None))
            raw = raw[4:]
    elif style < 0.84:
        # 0048-style prefix
        nat_fmt = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.NATIONAL)
        raw = f"00{num.country_code} {nat_fmt}"
    elif style < 0.92:
        nat_fmt = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.NATIONAL)
        raw = nat_fmt.replace(" ", "-" if rng.random() < 0.5 else ".")
    else:
        intl = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
        raw = intl.replace(" ", "-") if rng.random() < 0.5 else intl

    raw = raw.strip()
    pieces.append((raw, "PHONE"))
    e164 = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
    return {
        "raw": raw,
        "e164": e164,
        "calling": f"+{num.country_code}",
        "pieces": pieces,
        "iso": iso,
    }


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------

def gen_company_name(rng: random.Random, iso: str) -> str:
    lang = COUNTRIES[iso]["lang"]
    words = COMPANY_WORDS.get(lang, COMPANY_WORDS["default"])
    suffixes = COMPANY_SUFFIXES.get(lang, COMPANY_SUFFIXES["en"])
    last = rng.choice(LAST_NAMES.get(lang, LAST_NAMES["en"]))
    pattern = rng.random()
    if pattern < 0.35:
        name = f"{last} {rng.choice(words)}"
    elif pattern < 0.6:
        name = f"{rng.choice(words)} {rng.choice(['Pro', 'Plus', 'Prime', 'Nord', 'Max', '24', 'Pol'])}"
    elif pattern < 0.8:
        name = f"{rng.choice(words)} {last}"
    else:
        name = f"{last} & {rng.choice(['Partners', 'Co', 'Syn', 'Group'])}"
    if rng.random() < 0.6:
        name += f" {rng.choice(suffixes)}"
    return name


def noise_piece(rng: random.Random, iso: str) -> str:
    meta = COUNTRIES[iso]
    lang = meta["lang"]
    t = rng.choice(NOISE_TEMPLATES)
    if "{nip}" in t:
        d = "".join(rng.choice(string.digits) for _ in range(10))
        t = t.format(nip=f"{d[:3]}-{d[3:6]}-{d[6:8]}-{d[8:]}")
    elif "{regon}" in t:
        t = t.format(regon="".join(rng.choice(string.digits) for _ in range(9)))
    elif "{krs}" in t:
        t = t.format(krs="".join(rng.choice(string.digits) for _ in range(10)))
    elif "{iban}" in t:
        t = t.format(iban=f"PL{rng.randint(10,99)} 1090 1014 0000 {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)}")
    elif "{email}" in t:
        t = t.format(email=f"kontakt@example{rng.randint(1,99)}.com")
    elif "{url}" in t:
        t = t.format(url=f"www.example{rng.randint(1,99)}.pl")
    elif "{order}" in t:
        t = t.format(order=str(rng.randint(10000, 999999)))
    elif "{price}" in t:
        t = t.format(price=f"{rng.randint(10, 9999)}")
    elif "{pct}" in t:
        t = t.format(pct=str(rng.randint(1, 99)))
    elif "{date}" in t:
        t = t.format(date=f"{rng.randint(1,28):02d}.{rng.randint(1,12):02d}.202{rng.randint(0,6)}")
    elif "{company}" in t:
        t = t.format(company=gen_company_name(rng, iso))
    elif "{code}" in t:
        t = t.format(code="".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(8)))
    elif "{page}" in t:
        t = t.format(page=rng.randint(1, 9), pages=rng.randint(10, 40))
    elif "{reason}" in t:
        t = t
    elif "{" in t:
        t = re.sub(r"\{[^}]+\}", "12", t)
    return t


# ---------------------------------------------------------------------------
# Record generation
# ---------------------------------------------------------------------------

def make_record(rng: random.Random, iso: str | None = None, partial: bool = True) -> dict[str, Any]:
    for _ in range(5):
        iso = iso or _pick_iso(rng)
        has_address = rng.random() < 0.86
        has_phone = rng.random() < 0.62
        has_person = rng.random() < 0.50
        if not (has_address or has_phone or has_person):
            continue
        addr = make_address(rng, iso, partial=partial) if has_address else None
        phones = []
        if has_phone:
            phones.append(gen_phone(rng, iso))
            if rng.random() < 0.22:
                phones.append(gen_phone(rng, iso))
        person = gen_person(rng, iso) if has_person else None
        # if partial and address present but all fields gone (shouldn't happen), skip
        return {
            "iso": iso,
            "addr": addr,
            "phones": phones,
            "person": person,
        }
    return {"iso": "PL", "addr": make_address(rng, "PL", partial=False), "phones": [], "person": None}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().casefold()


def _record_truth(rec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "firstName": None,
        "lastName": None,
        "street": None,
        "house": None,
        "flat": None,
        "postCode": None,
        "city": None,
        "region": None,
        "country": None,
        "countryCode": None,
        "phoneNumber": None,
        "phoneNumbers": [],
    }
    if rec.get("person"):
        out["firstName"] = rec["person"]["firstName"]
        out["lastName"] = rec["person"]["lastName"]
    addr = rec.get("addr")
    if addr:
        f = addr["fields"]
        for k in ["street", "house", "flat", "postCode", "city", "region", "country", "countryCode"]:
            out[k] = f.get(k)
        out["zipCode"] = out["postCode"]
    if rec.get("phones"):
        out["phoneNumbers"] = [p["e164"] for p in rec["phones"]]
        out["phoneNumber"] = rec["phones"][0]["e164"]
    return out


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def _render_address_labeled_fields(
    rng: random.Random,
    addr: dict[str, Any],
    lang: str | None = None,
) -> list[tuple[str, str, list[tuple[str, str | None]]]]:
    """Return (field_key, display_key_label, value_parts) for key-value forms."""
    if not addr:
        return []
    meta = COUNTRIES[addr["iso"]]
    native = meta["lang"]
    out: list[tuple[str, str, list[tuple[str, str | None]]]] = []
    f = addr["fields"]
    if addr["has_street"]:
        val_parts = [(f["street"], "STREET")]
        # sometimes include an abbrev prefix as unlabelled context in the value
        if native in {"pl", "ua", "cz"} and rng.random() < 0.18:
            pref = rng.choice(STREET_PREFIXES.get(native, ["ul."]))
            val_parts = [(pref + " ", None)] + val_parts
        out.append(("street", "street", val_parts))
    if addr["has_street"]:
        out.append(("house", "house", [(f["house"], "HOUSE")]))
    if addr["has_street"] and addr["has_flat"]:
        out.append(("flat", "flat", [(f["flat"], "FLAT")]))
    if addr["has_postcode"]:
        out.append(("postcode", "postcode", [(f["postCode"], "POSTCODE")]))
    if addr["has_city"]:
        out.append(("city", "city", [(f["city"], "CITY")]))
    if addr["has_region"]:
        out.append(("region", "region", [(f["region"], "REGION")]))
    if addr["has_country"]:
        if rng.random() < 0.5 and not addr["use_country_code"]:
            out.append(("country", "country", [(addr["country_name"], "COUNTRY")]))
        else:
            out.append(("countryCode", "countryCode", [(addr["country_code_display"], "COUNTRY_CODE")]))
    return out


def _render_person_labeled_fields(
    rng: random.Random, person: dict[str, Any], iso: str
) -> list[tuple[str, str, list[tuple[str, str | None]]]]:
    if not person:
        return []
    if rng.random() < 0.5:
        return [("fullName", "fullName", person_full_parts(person, rng))]
    return [
        ("firstName", "firstName", [(person["firstName"], "FIRST_NAME")]),
        ("lastName", "lastName", [(person["lastName"], "LAST_NAME")]),
    ]


def _render_phone_labeled_fields(
    rng: random.Random, phones: list[dict[str, Any]]
) -> list[tuple[str, str, list[tuple[str, str | None]]]]:
    return [("phone", "phone", list(p["pieces"])) for p in phones]


def _random_key_label(rng: random.Random, native: str, field: str) -> str:
    lang = _pick_label_lang(rng, native)
    key = rng.choice(labels_for(field, lang))
    if rng.random() < 0.25:
        key = key.upper()
    return key


def render_form(rng: random.Random, records: list[dict[str, Any]], noise: bool = True) -> LabeledText:
    b = LabeledText()
    for ri, rec in enumerate(records):
        iso = rec["iso"]
        native = COUNTRIES[iso]["lang"]
        entries: list[tuple[str, str, list[tuple[str, str | None]]]] = []
        if rec["addr"]:
            entries += _render_address_labeled_fields(rng, rec["addr"])
        if rec["person"]:
            entries += _render_person_labeled_fields(rng, rec["person"], iso)
        entries += _render_phone_labeled_fields(rng, rec["phones"])
        rng.shuffle(entries)
        # optionally interleave noise entries
        if noise and rng.random() < 0.55:
            entries.insert(
                rng.randrange(len(entries) + 1),
                ("noise", "noise", [(noise_piece(rng, iso), None)]),
            )
        if len(records) > 1:
            if rng.random() < 0.5:
                b.add(rng.choice([
                    f"Rekord {ri + 1}:\n", f"Record {ri + 1}:\n", f"#{ri + 1}\n",
                    f"--- {ri + 1} ---\n",
                ]))
            elif ri > 0:
                b.add("\n\n")
        line_fmt = rng.choice(["colon", "colon", "equals", "tab", "dash", "space"])
        for field, field_key, val_parts in entries:
            key_text = (
                noise_piece(rng, iso) if field == "noise" else _random_key_label(rng, native, field)
            )
            if field == "noise":
                b.add(key_text + rng.choice(["\n", "; ", " | "]))
                continue
            if line_fmt == "colon":
                sep = rng.choice([": ", ": ", ":  ", " : "])
            elif line_fmt == "equals":
                sep = rng.choice([" = ", "="])
            elif line_fmt == "tab":
                sep = "\t"
            elif line_fmt == "dash":
                sep = rng.choice([" - ", " – ", " — "])
            else:
                sep = " "
            if rng.random() < 0.06:
                b.add("• ")
            elif rng.random() < 0.04:
                b.add("- ")
            b.add(key_text)
            b.add(sep)
            b.add_parts(val_parts)
            if ri < len(records) - 1:
                rng_end = rng.choice(["\n", "\n"])
            else:
                rng_end = rng.choice(["\n", "\n", "\n", "; ", " | ", ", "])
            b.add(rng_end)
    # trailing newline trim not necessary
    return b


# --- JSON serializer with labelled values -----------------------------------

class LVal:
    __slots__ = ("parts",)

    def __init__(self, parts: list[tuple[str, str | None]]):
        self.parts = parts


def _write_json(
    obj: Any,
    b: LabeledText,
    indent: int | None = None,
    level: int = 0,
) -> None:
    if isinstance(obj, LVal):
        for txt, _ in obj.parts:
            if '"' in txt or "\\" in txt or "\n" in txt:
                raise ValueError(f"unsafe char in LVal {txt!r}")
        b.add('"')
        b.add_parts(obj.parts)
        b.add('"')
        return
    if isinstance(obj, str):
        b.add(json.dumps(obj, ensure_ascii=False))
        return
    if obj is None or isinstance(obj, bool):
        b.add("true" if obj is True else "false" if obj is False else "null")
        return
    if isinstance(obj, (int, float)):
        b.add(json.dumps(obj))
        return
    if isinstance(obj, list):
        if not obj:
            b.add("[]")
            return
        b.add("[")
        if indent:
            b.add("\n")
        for i, item in enumerate(obj):
            if i:
                b.add(",")
                if indent:
                    b.add("\n")
                else:
                    b.add(" ")
            if indent:
                b.add(" " * (indent * (level + 1)))
            _write_json(item, b, indent, level + 1)
        if indent:
            b.add("\n" + " " * (indent * level))
        b.add("]")
        return
    if isinstance(obj, dict):
        if not obj:
            b.add("{}")
            return
        b.add("{")
        if indent:
            b.add("\n")
        for i, (k, v) in enumerate(obj.items()):
            if i:
                b.add(",")
                if indent:
                    b.add("\n")
                else:
                    b.add(" ")
            if indent:
                b.add(" " * (indent * (level + 1)))
            b.add(json.dumps(k, ensure_ascii=False))
            b.add(": " if indent else ":")
            _write_json(v, b, indent, level + 1)
        if indent:
            b.add("\n" + " " * (indent * level))
        b.add("}")
        return
    raise TypeError(type(obj))


JSON_KEYS: dict[str, list[str]] = {
    "firstName": ["givenName", "firstName", "first_name", "imie", "vorname", "prenom", "nombre", "firstname"],
    "lastName": ["familyName", "lastName", "last_name", "nazwisko", "nachname", "nom", "apellido", "surname"],
    "fullName": ["name", "fullName", "full_name", "contactName", "imie_i_nazwisko", "osoba_kontaktowa"],
    "street": ["streetAddress", "street", "street_address", "ulica", "strasse", "rue", "calle", "via", "straat"],
    "house": ["houseNumber", "house_number", "house", "nr_domu", "buildingNumber", "streetNumber", "hausnummer"],
    "flat": ["flat", "apartment", "apt", "unit", "nr_lokalu", "lokal", "wohnung", "appartement"],
    "postcode": ["postalCode", "postCode", "postcode", "zipCode", "zip_code", "zip", "kod_pocztowy", "plz", "code_postal", "codigo_postal", "cap", "psc", "postnummer"],
    "city": ["addressLocality", "city", "locality", "miasto", "miejscowosc", "ort", "ville", "ciudad", "citta", "plaats", "mesto", "stadt"],
    "region": ["addressRegion", "region", "state", "wojewodztwo", "province", "provincia", "bundesland", "land"],
    "country": ["addressCountry", "country", "kraj", "pays", "pais", "paese", "land", "countryName"],
    "countryCode": ["countryCode", "country_code", "kod_kraju", "isoCountry", "addressCountryCode", "iso"],
    "phone": ["telephone", "phone", "phoneNumber", "phone_number", "tel", "telefon", "mobile", "contactPhone"],
}

NOISE_KEYS = ["email", "url", "website", "vatID", "taxID", "nip", "regon", "krs", "companyName",
              "openingHours", "description", "note", "id", "priceRange", "foundingDate", "name"]


def _json_value_parts(rng: random.Random, field: str, parts: list[tuple[str, str | None]]) -> LVal:
    return LVal(parts)


def _address_json_object(rng: random.Random, addr: dict[str, Any], schema: bool = True) -> dict[str, Any]:
    iso = addr["iso"]
    f = addr["fields"]
    lang = COUNTRIES[iso]["lang"]
    obj: dict[str, Any] = {}
    if schema and rng.random() < 0.6:
        obj["@type"] = "PostalAddress"
    style = addr["style"]
    # sometimes combined streetAddress / address string, sometimes separate fields
    combined_mode = rng.random() < 0.30
    street_first = rng.random() < 0.5

    def key(field: str) -> str:
        keys = JSON_KEYS[field]
        if schema:
            # prefer canonical schema.org keys
            canonical = {
                "street": "streetAddress", "house": "houseNumber", "flat": "apartment",
                "postcode": "postalCode", "city": "addressLocality",
                "region": "addressRegion", "country": "addressCountry",
                "countryCode": "countryCode", "firstName": "givenName",
                "lastName": "familyName", "fullName": "name", "phone": "telephone",
            }[field]
            return canonical if rng.random() < 0.8 else rng.choice(keys)
        return rng.choice(keys)

    items: list[tuple[str, Any]] = []
    if addr["has_street"]:
        if combined_mode:
            sp = street_line_parts(addr, rng)
            items.append((key("street"), LVal(sp)))
            if addr["has_flat"] and any(lab == "FLAT" for _, lab in sp):
                pass
            elif addr["has_flat"]:
                items.append((key("flat"), LVal([(f["flat"], "FLAT")])))
        else:
            if street_first:
                items.append((key("street"), LVal([(f["street"], "STREET")])))
                items.append((key("house"), LVal([(f["house"], "HOUSE")])))
            else:
                items.append((key("house"), LVal([(f["house"], "HOUSE")])))
                items.append((key("street"), LVal([(f["street"], "STREET")])))
            if addr["has_flat"]:
                items.append((key("flat"), LVal([(f["flat"], "FLAT")])))
    if addr["has_postcode"]:
        items.append((key("postcode"), LVal([(f["postCode"], "POSTCODE")])))
    if addr["has_city"]:
        items.append((key("city"), LVal([(f["city"], "CITY")])))
    if addr["has_region"]:
        items.append((key("region"), LVal([(f["region"], "REGION")])))
    if addr["has_country"]:
        if rng.random() < 0.35:
            items.append((key("countryCode"), LVal([(addr["country_code_display"], "COUNTRY_CODE")])))
        else:
            if rng.random() < 0.2:
                # object form {"@type": "Country", "name": "PL"}
                cval = LVal([(addr["country_code_display"], "COUNTRY_CODE")]) if addr["use_country_code"] else LVal([(addr["country_name"], "COUNTRY")])
                items.append((key("country"), {"@type": "Country", "name": cval}))
            else:
                parts = [(addr["country_code_display"], "COUNTRY_CODE")] if addr["use_country_code"] else [(addr["country_name"], "COUNTRY")]
                items.append((key("country"), LVal(parts)))
    rng.shuffle(items)
    # nested or flat
    return dict(items)


def _record_json_object(rng: random.Random, rec: dict[str, Any], schema: bool) -> dict[str, Any]:
    iso = rec["iso"]
    lang = COUNTRIES[iso]["lang"]
    items: list[tuple[str, Any]] = []
    if schema:
        obj_type = rng.choice(["Organization", "LocalBusiness", "Place", "Corporation", "Store", "ProfessionalService"])
        items.append(("@type", obj_type))
    if rng.random() < 0.55:
        items.append(("name", gen_company_name(rng, iso)))
    if rec["addr"]:
        if rng.random() < 0.25:
            items.append(("address", LVal(inline_address_parts(
                rec["addr"], rng, allow_country_start=False, allow_newlines=False
            ))))
        else:
            items.append(("address", _address_json_object(rng, rec["addr"], schema=schema)))
    if rec["person"]:
        p = rec["person"]
        nested_prob = 0.75 if schema else 0.45
        if rng.random() < nested_prob:
            # nested Person object (in schema.org "name" at top level is the company)
            pobj: dict[str, Any] = {}
            if schema:
                pobj["@type"] = "Person"
            if rng.random() < 0.5:
                pobj["givenName"] = LVal([(p["firstName"], "FIRST_NAME")])
                pobj["familyName"] = LVal([(p["lastName"], "LAST_NAME")])
            else:
                pobj["name"] = LVal(person_full_parts(p, rng))
            items.append((rng.choice(["founder", "employee", "contactPoint", "contact", "person", "owner", "manager"]), pobj))
        else:
            if rng.random() < 0.5:
                pkey = rng.choice([
                    "fullName", "contactName", "full_name", "osoba_kontaktowa",
                    "contactPerson", "personName",
                ] + ([] if schema else ["name", "imie_i_nazwisko"]))
                items.append((pkey, LVal(person_full_parts(p, rng))))
            else:
                items.append(("givenName", LVal([(p["firstName"], "FIRST_NAME")])))
                items.append(("familyName", LVal([(p["lastName"], "LAST_NAME")])))
    for phone in rec["phones"]:
        items.append(("telephone", LVal(list(phone["pieces"]))))
    if rng.random() < 0.4:
        items.append(("email", f"info@example{rng.randint(1, 99)}.com"))
    if rng.random() < 0.35:
        items.append(("vatID", f"PL{rng.randint(1000000000, 9999999999)}"))
    if rng.random() < 0.25:
        items.append(("url", f"https://example{rng.randint(1, 99)}.pl"))
    rng.shuffle(items)
    if schema:
        d = {"@context": "https://schema.org"} if rng.random() < 0.6 else {}
        d.update(dict(items))
        return d
    # localized key variants for flat json
    out: dict[str, Any] = {}
    for k, v in items:
        if k in {"email", "url", "vatID", "givenName", "familyName", "founder", "employee", "contactPoint", "contact", "person", "owner", "manager", "@type", "@context", "fullName", "contactName", "full_name", "osoba_kontaktowa", "contactPerson", "personName", "imie_i_nazwisko"}:
            out[k] = v
        elif k == "telephone":
            out[rng.choice(JSON_KEYS["phone"])] = v
        elif k == "name":
            out[rng.choice(["name", "company", "nazwa", "firma", "companyName"])] = v
        elif k == "address":
            out[rng.choice(["address", "adres", "adresse", "direccion"])] = v
        else:
            out[k] = v
    shuffled = list(out.items())
    rng.shuffle(shuffled)
    return dict(shuffled)


def render_json(rng: random.Random, records: list[dict[str, Any]], schema: bool | None = None) -> LabeledText:
    if schema is None:
        schema = rng.random() < 0.7
    objs = [_record_json_object(rng, rec, schema) for rec in records]
    if len(objs) == 1 and rng.random() < 0.8:
        root: Any = objs[0]
    else:
        if schema and rng.random() < 0.5:
            root = {"@context": "https://schema.org", "@graph": objs}
        else:
            root = objs
    indent = rng.choice([None, 2, 2, 4])
    b = LabeledText()
    _write_json(root, b, indent=indent)
    return b


def render_jsonld_script(rng: random.Random, records: list[dict[str, Any]]) -> LabeledText:
    inner = render_json(rng, records, schema=True)
    b = LabeledText()
    b.add('<script type="application/ld+json">\n')
    b.append(inner)
    b.add("\n</script>")
    return b


def _free_address_parts(rng: random.Random, addr: dict[str, Any]) -> list[tuple[str, str | None]]:
    parts: list[tuple[str, str | None]] = []
    style = addr["style"]
    # sometimes chunk label in native/other language
    if rng.random() < 0.35:
        lang = _pick_label_lang(rng, addr["lang"])
        labels = CHUNK_LABELS.get(lang) or CHUNK_LABELS["en"]
        lab = rng.choice(labels).rstrip(":")
        if rng.random() < 0.25:
            lab = lab.upper()
        parts.append((lab + rng.choice([": ", ": ", " "]), None))
    inline = inline_address_parts(addr, rng)
    parts += inline
    return parts


def _free_phone_parts(rng: random.Random, phone: dict[str, Any], iso: str) -> list[tuple[str, str | None]]:
    native = COUNTRIES[iso]["lang"]
    parts: list[tuple[str, str | None]] = []
    if rng.random() < 0.7:
        lang = _pick_label_lang(rng, native)
        lab = rng.choice(labels_for("phone", lang))
        if rng.random() < 0.25:
            lab = lab.upper()
        parts.append((lab + rng.choice([": ", ".", " ", " – "]), None))
    parts += list(phone["pieces"])
    return parts


def _free_person_parts(rng: random.Random, person: dict[str, Any], iso: str) -> list[tuple[str, str | None]]:
    native = COUNTRIES[iso]["lang"]
    parts: list[tuple[str, str | None]] = []
    if rng.random() < 0.65:
        lang = _pick_label_lang(rng, native)
        lab = rng.choice(labels_for("fullName", lang))
        if rng.random() < 0.25:
            lab = lab.upper()
        parts.append((lab + rng.choice([": ", ": ", " – ", " "]), None))
    if rng.random() < 0.25 and person.get("title"):
        parts.append((person["title"] + " ", None))
        p = dict(person)
        p["title"] = None
        parts += person_full_parts(p, rng)
    else:
        parts += person_full_parts(person, rng)
    return parts


def render_free(rng: random.Random, records: list[dict[str, Any]], noise: bool = True) -> LabeledText:
    b = LabeledText()
    for ri, rec in enumerate(records):
        iso = rec["iso"]
        blocks: list[list[tuple[str, str | None]]] = []
        # optionally prepend company name for realism
        if rng.random() < 0.35:
            comp = gen_company_name(rng, iso)
            blocks.append([(comp, None)])
        if rec["addr"]:
            blocks.append(_free_address_parts(rng, rec["addr"]))
        for phone in rec["phones"]:
            blocks.append(_free_phone_parts(rng, phone, iso))
        if rec["person"]:
            blocks.append(_free_person_parts(rng, rec["person"], iso))
        if noise:
            for _ in range(rng.randint(0, 2)):
                blocks.append([(noise_piece(rng, iso), None)])
        rng.shuffle(blocks)
        if len(records) > 1:
            if ri > 0:
                b.add(rng.choice(["\n\n", "\n\n---\n", "\n\n***\n", " || ", "\n"]))
            if rng.random() < 0.35:
                b.add(rng.choice(["Oddział " + str(ri + 1) + ": ", "Magazyn " + str(ri + 1) + ": ",
                                  "Biuro " + str(ri + 1) + ": ", "Contact " + str(ri + 1) + ": ",
                                  f"#{ri + 1}: "]))
        # separators between blocks
        sep_style = rng.random()
        sep = "\n" if sep_style < 0.45 else rng.choice([", ", " • ", " | ", "; ", " / "])
        for i, block in enumerate(blocks):
            if i:
                b.add(sep)
            b.add_parts(block)
        if ri < len(records) - 1:
            continue
    return b


def render_negative(rng: random.Random, iso: str | None = None) -> LabeledText:
    iso = iso or _pick_iso(rng)
    b = LabeledText()
    n = rng.randint(1, 5)
    for i in range(n):
        if i:
            b.add(rng.choice(["\n", ", ", " | ", ". "]))
        if rng.random() < 0.35:
            b.add(gen_company_name(rng, iso))
            b.add(rng.choice([" — ", "\n", ": ", " "]))
        b.add(noise_piece(rng, iso))
    return b


def render_mixed(rng: random.Random, records: list[dict[str, Any]]) -> LabeledText:
    # A structured block (JSON-LD or form) plus free-text footer mentioning
    # some of the same or additional info, with noise in between.
    b = LabeledText()
    mode = rng.random()
    if mode < 0.45:
        b.append(render_jsonld_script(rng, records) if rng.random() < 0.4 else render_json(rng, records, schema=True))
        b.add(rng.choice(["\n\n", "\n---\n"]))
        b.append(render_free(rng, [make_record(rng, partial=True)], noise=True))
    elif mode < 0.75:
        b.append(render_form(rng, records))
        b.add(rng.choice(["\n\n", "\n---\n", "\nKontakt:\n"]))
        b.append(render_free(rng, [make_record(rng, partial=True)], noise=True))
    else:
        b.append(render_free(rng, records, noise=True))
        b.add(rng.choice(["\n\n", "\n---\n"]))
        b.append(render_form(rng, [make_record(rng, partial=True)]))
    return b


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_example(rng: random.Random) -> dict[str, Any]:
    mode_r = rng.random()
    records: list[dict[str, Any]] = []
    if mode_r < 0.09:
        mode = "negative"
        b = render_negative(rng)
    else:
        n_rec = 1
        if mode_r > 0.78:
            n_rec = rng.choice([2, 2, 2, 3])
        records = [make_record(rng, partial=True) for _ in range(n_rec)]
        if mode_r < 0.39:
            mode = "free"
            b = render_free(rng, records, noise=rng.random() < 0.75)
        elif mode_r < 0.61:
            mode = "form"
            b = render_form(rng, records, noise=rng.random() < 0.6)
        elif mode_r < 0.81:
            mode = "jsonld"
            if rng.random() < 0.15:
                b = render_jsonld_script(rng, records)
            else:
                b = render_json(rng, records, schema=True)
        elif mode_r < 0.90:
            mode = "json"
            b = render_json(rng, records, schema=False)
        else:
            mode = "mixed"
            b = render_mixed(rng, records)

    text = b.text
    if not text.strip():
        text = "brak danych"
        b = LabeledText()
        b.add(text)
    # validate spans
    spans = sorted(b.spans)
    for (a, c, _), (a2, _, _) in zip(spans, spans[1:]):
        if c > a2:
            raise AssertionError(f"overlapping spans in {mode}: {text[a:c]!r} / {text[a2:]!r}")
    truths = []
    for r in records:
        t = _record_truth(r)
        # Reconcile truth with what was actually rendered in the text (e.g. region
        # is not always emitted, phones may appear in a shuffled order).
        folded = _fold(text)
        for key in ("firstName", "lastName", "street", "house", "flat", "postCode", "city", "region"):
            val = t.get(key)
            if val and _fold(val) not in folded:
                t[key] = None
        if t.get("postCode") is None:
            t["zipCode"] = None
        # order phones by first appearance in text
        if r.get("phones"):
            positioned = []
            for ph in r["phones"]:
                pos = text.find(ph["raw"])
                positioned.append((pos if pos >= 0 else 10**9, ph["e164"]))
            positioned.sort(key=lambda x: x[0])
            t["phoneNumbers"] = [e for _, e in positioned]
            t["phoneNumber"] = t["phoneNumbers"][0] if t["phoneNumbers"] else None
        truths.append(t)
    return {
        "text": text,
        "spans": [[a, c, lab] for a, c, lab in spans],
        "mode": mode,
        "records": truths,
    }


def generate_dataset(seed: int, n: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [generate_example(rng) for _ in range(n)]


if __name__ == "__main__":
    # quick smoke test
    rng = random.Random(42)
    for i in range(5):
        ex = generate_example(rng)
        print("=" * 60, ex["mode"])
        print(ex["text"])
        print("spans:", [(ex["text"][a:b], l) for a, b, l in ex["spans"]])
