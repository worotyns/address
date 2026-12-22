"""Normalization of extracted raw spans into canonical teleaddress fields."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import phonenumbers

from .countries import (
    COUNTRIES,
    canonicalize_postcode,
    resolve_country,
    validate_postcode,
)

_CITY_INDEX: dict[str, set[str]] | None = None


def _norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()


def city_index() -> dict[str, set[str]]:
    global _CITY_INDEX
    if _CITY_INDEX is None:
        import json
        from pathlib import Path

        path = Path(__file__).parent / "data" / "cities.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        idx: dict[str, set[str]] = {}
        for iso, entries in data.items():
            for e in entries:
                for key in {_norm_key(e["name"]), _norm_key(e["ascii"])}:
                    idx.setdefault(key, set()).add(iso)
        _CITY_INDEX = idx
    return _CITY_INDEX


def clean_text_span(s: str | None) -> str | None:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", s).strip(" \t\r\n,;|•-–—")
    return s or None


def smart_case(s: str | None) -> str | None:
    s = clean_text_span(s)
    if not s:
        return None
    # Only fix strings that are entirely uppercase (avoid mangling "McDonald" etc.)
    letters = [c for c in s if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        def cap_part(p: str) -> str:
            return p[:1].upper() + p[1:].lower() if p else p

        return re.sub(r"([\wÀ-ÿ'’]+)", lambda m: cap_part(m.group(1)), s)
    return s


def normalize_person_name(s: str | None) -> str | None:
    return smart_case(s)


def normalize_city(s: str | None) -> str | None:
    return smart_case(s)


def normalize_street(s: str | None) -> str | None:
    s = clean_text_span(s)
    if not s:
        return None
    s = re.sub(
        r"^(?:ul\.?|ulica|al\.?|aleja|os\.?|osiedle|pl\.?|plac|вул\.?|вулиця|просп\.?|бульв\.?|пл\.?|пров\.?)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return smart_case(s)


def normalize_house_flat(
    house: str | None, flat: str | None
) -> tuple[str | None, str | None]:
    house = clean_text_span(house)
    flat = clean_text_span(flat)
    if house:
        # strip trailing unit words that leaked into house (e.g. "12 m.")
        if not flat:
            m = re.match(r"^(\d+[A-Za-z]?)\s*[/\\]\s*(\d+[A-Za-z]?)$", house)
            if m:
                house, flat = m.group(1), m.group(2)
            else:
                m = re.match(
                    r"^(\d+[A-Za-z]?)\s*(?:m\.?|mieszkanie|mieszk\.?|lok\.?|lokal|apt\.?|apartment|#)\s*(\d+[A-Za-z]?)$",
                    house,
                    flags=re.IGNORECASE,
                )
                if m:
                    house, flat = m.group(1), m.group(2)
        house = house.upper() if house.isalpha() and len(house) <= 2 else house
        if flat:
            flat = flat.strip()
    return house or None, flat or None


def normalize_region(raw: str | None, iso: str | None = None) -> str | None:
    """Canonicalize a region/state/province name using country metadata when possible."""
    s = clean_text_span(raw)
    if not s:
        return None
    key = _norm_key(s)
    if iso and iso in COUNTRIES:
        for reg in COUNTRIES[iso]["regions"]:
            if _norm_key(reg) == key:
                return reg
    # try all countries (short all-caps codes like TX / IL / QLD)
    for meta in COUNTRIES.values():
        for reg in meta["regions"]:
            if _norm_key(reg) == key:
                return reg
    # short all-caps token (<= 3 chars): keep uppercase, else title-case
    if len(s) <= 3 and s.isupper():
        return s
    return smart_case(s)


def normalize_postcode(raw: str | None, iso: str | None) -> str | None:
    raw = clean_text_span(raw)
    if not raw:
        return None
    return canonicalize_postcode(raw, iso)


def normalize_country(raw: str | None) -> tuple[str | None, str | None]:
    """Return (iso2, canonical English name)."""
    if not raw:
        return None, None
    raw = clean_text_span(raw)
    iso = resolve_country(raw)
    if iso is None:
        # try trimming sentence words around the country name / longest alias match
        key = _norm_key(raw)
        best = None
        for alias_norm, cand in _iter_alias_keys():
            if alias_norm and alias_norm in key and len(alias_norm) >= 3:
                if best is None or len(alias_norm) > len(best[0]):
                    best = (alias_norm, cand)
        if best:
            iso = best[1]
    if iso is None:
        return None, None
    return iso, COUNTRIES[iso]["name"]


_ALIAS_KEYS: list[tuple[str, str]] | None = None


def _iter_alias_keys():
    global _ALIAS_KEYS
    if _ALIAS_KEYS is None:
        from .countries import ALIAS_TO_ISO

        _ALIAS_KEYS = sorted(ALIAS_TO_ISO.items(), key=lambda kv: -len(kv[0]))
    return _ALIAS_KEYS


def infer_country(
    city: str | None,
    postcode: str | None,
    phone_e164s: list[str] | None = None,
    region: str | None = None,
) -> str | None:
    candidates: set[str] | None = None

    if city:
        city_isos = city_index().get(_norm_key(city))
        if city_isos:
            candidates = set(city_isos)

    if region:
        rkey = _norm_key(region)
        region_isos = {
            iso for iso, meta in COUNTRIES.items()
            if any(_norm_key(r) == rkey for r in meta["regions"])
        }
        if region_isos:
            if candidates is not None:
                both = candidates & region_isos
                candidates = both or candidates if len(region_isos) > 1 else region_isos
            else:
                candidates = region_isos

    if postcode:
        raw = postcode.strip().upper()
        compact = re.sub(r"[\s\-]", "", raw)
        # Raw matches first (canonical punctuation present)
        iso_matches = {iso for iso in COUNTRIES if validate_postcode(raw, iso)}
        if not iso_matches:
            # allow missing punctuation / spacing variations
            iso_matches = {
                iso for iso in COUNTRIES
                if validate_postcode(canonicalize_postcode(raw, iso), iso)
            }
        elif raw.isdigit():
            # plain digits without any punctuation are plausible for many countries
            iso_matches |= {
                iso for iso in COUNTRIES
                if POSTCODE_DIGITS_ONLY.get(iso) == len(raw)
            }
        if iso_matches:
            narrowed = (candidates & iso_matches) if candidates else iso_matches
            if narrowed:
                candidates = narrowed
            elif candidates is None:
                candidates = iso_matches

    if candidates and len(candidates) == 1:
        return next(iter(candidates))

    if phone_e164s:
        callings: set[str] = set()
        for num in phone_e164s:
            try:
                parsed = phonenumbers.parse(num, None)
                if parsed.country_code:
                    callings.add(str(parsed.country_code))
            except Exception:
                pass
        if len(callings) == 1:
            calling = next(iter(callings))
            isos = [iso for iso in COUNTRIES if COUNTRIES[iso]["calling"] == calling]
            if len(isos) == 1:
                return isos[0]

    return None


POSTCODE_DIGITS_ONLY = {
    "PL": 5, "DE": 5, "FR": 5, "ES": 5, "IT": 5, "UA": 5, "FI": 5, "HR": 5,
    "TR": 5, "EE": 5, "US": 5, "CZ": 5, "SK": 5, "SE": 5, "GR": 5, "LT": 5,
    "AU": 4, "AT": 4, "CH": 4, "BE": 4, "NO": 4, "DK": 4, "HU": 4, "BG": 4,
    "LV": 4, "RO": 6, "CA": 6, "PT": 7, "IE": 7, "BR": 8,
}

_PHONE_TYPE_MAP = {
    phonenumbers.PhoneNumberType.FIXED_LINE: "landline",
    phonenumbers.PhoneNumberType.MOBILE: "mobile",
    phonenumbers.PhoneNumberType.FIXED_LINE_OR_MOBILE: "landline_or_mobile",
    phonenumbers.PhoneNumberType.TOLL_FREE: "toll_free",
    phonenumbers.PhoneNumberType.PREMIUM_RATE: "premium_rate",
    phonenumbers.PhoneNumberType.SHARED_COST: "shared_cost",
    phonenumbers.PhoneNumberType.VOIP: "voip",
    phonenumbers.PhoneNumberType.PERSONAL_NUMBER: "personal_number",
    phonenumbers.PhoneNumberType.PAGER: "pager",
    phonenumbers.PhoneNumberType.UAN: "uan",
    phonenumbers.PhoneNumberType.VOICEMAIL: "voicemail",
    phonenumbers.PhoneNumberType.UNKNOWN: "unknown",
}


def normalize_phone(raw: str | None, region_hint: str | None = None) -> dict[str, Any]:
    """Parse/normalize a phone number. Returns dict with number/calling/type."""
    raw = clean_text_span(raw)
    if not raw:
        return {"number": None, "raw": raw, "countryCode": None, "type": None}
    # strip a leading tel: if it leaked in
    s = re.sub(r"^tel:\s*", "", raw, flags=re.IGNORECASE).strip()
    if s.startswith("00") and len(s) > 4:
        # international dialling prefix: 0044 ... -> +44 ...
        s = "+" + s[2:].lstrip()
    parsed = None
    region = region_hint if region_hint in COUNTRIES else None
    for candidate in ([s, re.sub(r"[\s().\-/]", "", s)]):
        try:
            parsed = phonenumbers.parse(candidate, region)
            break
        except phonenumbers.NumberParseException:
            parsed = None
    if parsed is not None and (parsed.country_code or s.startswith("+")):
        if not s.startswith("+") and region is None and parsed.country_code:
            # phonenumbers.parse without region fails unless intl; no issue
            pass
        e164 = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        calling = f"+{parsed.country_code}" if parsed.country_code else None
        ntype = _PHONE_TYPE_MAP.get(phonenumbers.number_type(parsed), "unknown")
        return {"number": e164, "raw": raw, "countryCode": calling, "type": ntype}

    # Local number without region hint: find plausible regions
    if not s.startswith("+") and not s.startswith("00"):
        plausible = []
        for iso in COUNTRIES:
            try:
                p = phonenumbers.parse(s, iso)
                if phonenumbers.is_possible_number(p) and p.country_code:
                    plausible.append((iso, p))
            except phonenumbers.NumberParseException:
                continue
        if len(plausible) == 1:
            iso, p = plausible[0]
            e164 = phonenumbers.format_number(p, phonenumbers.PhoneNumberFormat.E164)
            return {
                "number": e164,
                "raw": raw,
                "countryCode": f"+{p.country_code}",
                "type": _PHONE_TYPE_MAP.get(phonenumbers.number_type(p), "unknown"),
                "inferredRegion": iso,
            }
        elif len(plausible) > 1 and region_hint is None:
            # prefer region matching digits length? keep cleaned raw + digits
            pass

    cleaned = re.sub(r"[^\d+]", "", s)
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    if sum(ch.isdigit() for ch in cleaned) < 5:
        # too short to be a phone number (spurious punctuation / digits)
        return {"number": None, "raw": raw, "countryCode": None, "type": None, "valid": False}
    return {
        "number": cleaned,
        "raw": raw,
        "countryCode": None,
        "type": None,
        "valid": False,
    }
