"""Assemble predicted spans into normalized contact records."""

from __future__ import annotations

import re
from typing import Any

from .countries import COUNTRIES
from .normalize import (
    clean_text_span,
    infer_country,
    normalize_city,
    normalize_country,
    normalize_house_flat,
    normalize_person_name,
    normalize_phone,
    normalize_postcode,
    normalize_region,
    normalize_street,
    smart_case,
)

ADDR_TYPES = {"STREET", "HOUSE", "FLAT", "CITY", "REGION", "POSTCODE", "COUNTRY", "COUNTRY_CODE"}
NAME_TYPES = {"FIRST_NAME", "LAST_NAME"}

EMPTY_RECORD_FIELDS = [
    "firstName",
    "lastName",
    "phoneNumber",
    "phoneNumbers",
    "phoneCountryCode",
    "phoneType",
    "street",
    "house",
    "flat",
    "postCode",
    "zipCode",
    "city",
    "region",
    "country",
    "countryCode",
]


_ORG_TYPE_HINTS = {
    "organization", "localbusiness", "corporation", "store", "place",
    "professionalservice", "restaurant", "hotel", "hospital", "school",
    "college", "university", "ngo", "governmentorganization", "sportsorganization",
    "newsmediaorganization", "medicalorganization", "automotivebusiness",
}


def _json_org_names(text: str) -> set[str]:
    """Collect company/organization 'name' strings from a JSON / JSON-LD document.

    In schema.org, ``name`` on an Organization/LocalBusiness is the company name,
    not a person name, even though the token pattern looks like a full name.
    """
    import json

    src = text.strip()
    m = re.match(r"^<script[^>]*>\s*(.*?)\s*</script>$", src, flags=re.DOTALL | re.IGNORECASE)
    if m:
        src = m.group(1).strip()
    if not src or src[0] not in "[{":
        return set()
    try:
        data = json.loads(src)
    except Exception:
        return set()

    names: set[str] = set()
    is_jsonld_doc = isinstance(data, dict) and (
        "@context" in data or "@graph" in data
    )

    def walk(node: Any, inside_person: bool = False, is_root: bool = False) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, inside_person)
            return
        if not isinstance(node, dict):
            return
        node_type = str(node.get("@type", "")).lower()
        is_person = "person" in node_type
        is_org = any(h in node_type for h in _ORG_TYPE_HINTS)
        if isinstance(node.get("name"), str) and not is_person and not inside_person:
            # In schema.org / JSON-LD, "name" on an Organization-ish object is a
            # company name. In plain JSON without @type, "name" is often a person.
            if is_org or (is_root and is_jsonld_doc and "@type" not in node):
                names.add(node["name"].strip())
        for k, v in node.items():
            if k == "name":
                continue
            walk(v, inside_person or is_person)

    walk(data, is_root=True)
    return {n for n in names if n}


def merge_adjacent_spans(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    out: list[dict[str, Any]] = []
    for sp in spans:
        sp = dict(sp)
        sp["text"] = text[sp["start"] : sp["end"]].strip()
        if not sp["text"] or sp["type"] == "O":
            continue
        if out and out[-1]["type"] == sp["type"]:
            gap = text[out[-1]["end"] : sp["start"]]
            if sp["type"] == "PHONE":
                ok = bool(re.fullmatch(r"[ \t.\-()]*", gap))
            else:
                ok = bool(re.fullmatch(r"[ \t]+", gap))
            if ok:
                out[-1]["end"] = sp["end"]
                out[-1]["text"] = text[out[-1]["start"] : out[-1]["end"]].strip()
                continue
        out.append(sp)
    return out


def _join_span_texts(spans: list[dict[str, Any]]) -> str | None:
    if not spans:
        return None
    spans = sorted(spans, key=lambda s: s["start"])
    return clean_text_span(" ".join(s["text"] for s in spans))


_UNIT_CONTEXT_RE = re.compile(
    r"(?:apt|apartment|suite|ste|unit|flat|#|lokal|mieszkanie|mieszk|m\.|lok\.?|pok\.?|office|oficina|"
    r"appt|appartement|wohnung|whg|оф[іи]с|кв\.?|biuro|sala|room|zimmer|büro|ap\.?)\s*\.?\s*$",
    re.IGNORECASE,
)


def _build_address_clusters(
    addr_spans: list[dict[str, Any]],
    text: str = "",
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    prev_end = 0
    for sp in addr_spans:
        t = sp["type"]
        if text:
            gap = text[prev_end : sp["start"]]
            # a tiny bare number right after a unit keyword is a flat/office, not a postcode
            if (
                t == "POSTCODE"
                and re.fullmatch(r"\d{1,3}", sp["text"].strip())
                and _UNIT_CONTEXT_RE.search(gap)
            ):
                t = "FLAT"
                sp = dict(sp, type="FLAT")
            if t == "REGION" and re.match(r"^\d", sp["text"].strip()):
                # things like "3ºB" / "2A" are flats, not regions
                t = "FLAT"
                sp = dict(sp, type="FLAT")
            if cur is not None and t == "HOUSE" and "HOUSE" in cur["fields"]:
                # "456 Oak Avenue, Suite 200" -> the second number is a flat/unit;
                # also "Calle Mayor 25, 3ºB" (number right after a number, no words between)
                if _UNIT_CONTEXT_RE.search(gap) or (
                    "STREET" in cur["fields"] and re.fullmatch(r"[\s,;/\-º°ª]*", gap)
                ):
                    t = "FLAT"
                    sp = dict(sp, type="FLAT")
            if t == "STREET" and cur is not None and "HOUSE" not in cur["fields"] and cur["fields"].get("FLAT"):
                # "12 High Street" mislabelled as FLAT: the number right before the
                # street name is the house number (when two numbers precede it, the
                # closer one is the house and the earlier one a unit/flat)
                flats = cur["fields"]["FLAT"]
                last = flats[-1]
                between = text[last["end"] : sp["start"]]
                if re.fullmatch(r"[\s,]*", between):
                    flats.pop()
                    if not flats:
                        cur["fields"].pop("FLAT", None)
                    last = dict(last, type="HOUSE")
                    cur["fields"].setdefault("HOUSE", []).append(last)
                    cur["spans"] = [last if s is last else s for s in cur["spans"]]
        start_new = cur is None
        if cur is not None:
            existing = cur["fields"]
            if t in {"STREET", "HOUSE", "POSTCODE", "REGION"} and t in existing:
                start_new = True
            if t == "FLAT" and "FLAT" in existing:
                # consecutive unit numbers before a street are kept in one cluster
                # ("Unit 5, 12 High Street"); otherwise a new FLAT starts a new address
                if any(k in existing for k in ("STREET", "HOUSE", "POSTCODE", "CITY")):
                    start_new = True
            elif t == "CITY" and "CITY" in existing and (
                any(k in existing for k in ("STREET", "HOUSE", "POSTCODE"))
            ):
                start_new = True
            elif t in {"COUNTRY", "COUNTRY_CODE"} and (
                "COUNTRY" in existing or "COUNTRY_CODE" in existing
            ) and any(k in existing for k in ("STREET", "HOUSE", "POSTCODE")):
                start_new = True
            # Huge gap + new street/postcode-ish anchor after a complete record
            if not start_new and t in {"STREET", "HOUSE", "POSTCODE"}:
                gap = sp["start"] - cur["end"]
                if gap > 180 and any(k in existing for k in ("CITY", "POSTCODE")) and (
                    cur.get("complete") is True
                ):
                    start_new = True
        if start_new:
            cur = {
                "fields": {},
                "spans": [],
                "start": sp["start"],
                "end": sp["end"],
                "complete": False,
            }
            clusters.append(cur)
        cur["spans"].append(sp)
        cur["fields"].setdefault(t, []).append(sp)
        cur["start"] = min(cur["start"], sp["start"])
        cur["end"] = max(cur["end"], sp["end"])
        if ("POSTCODE" in cur["fields"] and "CITY" in cur["fields"]) or (
            "STREET" in cur["fields"] and "HOUSE" in cur["fields"] and "CITY" in cur["fields"]
        ):
            cur["complete"] = True
        prev_end = max(prev_end, sp["end"])
    return clusters


def _build_person_entities(name_spans: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for sp in name_spans:
        if cur is not None:
            gap = text[cur["end"] : sp["start"]]
            same_or_missing = (
                sp["type"] not in cur["types"] or sp["type"] == "FIRST_NAME"
            )
            if re.fullmatch(r"[ \t,]*", gap) and same_or_missing and len(gap) <= 4:
                cur["spans"].append(sp)
                cur["types"][sp["type"]] = cur["types"].get(sp["type"], 0) + 1
                cur["end"] = max(cur["end"], sp["end"])
                continue
        cur = {
            "spans": [sp],
            "types": {sp["type"]: 1},
            "start": sp["start"],
            "end": sp["end"],
        }
        entities.append(cur)
    for e in entities:
        firsts = [s for s in e["spans"] if s["type"] == "FIRST_NAME"]
        lasts = [s for s in e["spans"] if s["type"] == "LAST_NAME"]
        e["firstName"] = _join_span_texts(firsts)
        e["lastName"] = _join_span_texts(lasts)
    return entities


def _distance_to_cluster(sp: dict[str, Any], cl: dict[str, Any]) -> int:
    if sp["start"] >= cl["start"] and sp["end"] <= cl["end"]:
        return 0
    return min(abs(sp["start"] - cl["end"]), abs(cl["start"] - sp["end"]))


def _assign_nearest(item_start: int, item_end: int, clusters: list[dict[str, Any]]) -> int:
    best_i = 0
    best_d = None
    probe = {"start": item_start, "end": item_end}
    for i, cl in enumerate(clusters):
        d = _distance_to_cluster(probe, cl)
        if best_d is None or d < best_d:
            best_d = d
            best_i = i
    return best_i


def _cluster_to_raw(cluster: dict[str, Any]) -> dict[str, Any]:
    fields = cluster["fields"]
    raw: dict[str, Any] = {}
    for t in ("STREET", "HOUSE", "FLAT", "POSTCODE", "CITY", "REGION", "COUNTRY", "COUNTRY_CODE"):
        raw[t] = _join_span_texts(fields.get(t, []))
    return raw


def _empty_record() -> dict[str, Any]:
    return {k: ([] if k == "phoneNumbers" else None) for k in EMPTY_RECORD_FIELDS}


def _finalize_record(
    raw_addr: dict[str, Any] | None,
    phone_spans: list[dict[str, Any]],
    person_entities: list[dict[str, Any]],
) -> dict[str, Any] | None:
    rec = _empty_record()

    if person_entities:
        # combine name fragments belonging to the same record: fields can be split
        # across lines/labels (e.g. "First name: Jan\nLast name: Kowalski")
        first = None
        last = None
        for p in person_entities:
            if first is None and p.get("firstName"):
                first = p["firstName"]
            if last is None and p.get("lastName"):
                last = p["lastName"]
        # a single entity carrying both wins
        for p in person_entities:
            if p.get("firstName") and p.get("lastName"):
                first, last = p["firstName"], p["lastName"]
                break
        rec["firstName"] = normalize_person_name(first)
        rec["lastName"] = normalize_person_name(last)

    raw_addr = raw_addr or {}
    street_raw = raw_addr.get("STREET")
    house_raw = raw_addr.get("HOUSE")
    flat_raw = raw_addr.get("FLAT")
    post_raw = raw_addr.get("POSTCODE")
    city_raw = raw_addr.get("CITY")
    region_raw = raw_addr.get("REGION")
    country_raw = raw_addr.get("COUNTRY")
    country_code_raw = raw_addr.get("COUNTRY_CODE")

    street = normalize_street(street_raw)
    house, flat = normalize_house_flat(house_raw, flat_raw)
    city = normalize_city(city_raw)

    # Resolve explicit country before region so region casing can use country metadata
    iso = None
    if country_raw:
        iso, _ = normalize_country(country_raw)
    if iso is None and country_code_raw:
        iso, _ = normalize_country(country_code_raw)
    if iso is None and country_raw:
        iso, _ = normalize_country(country_code_raw or "")
    if iso is None and country_code_raw:
        iso, _ = normalize_country(country_raw or "")

    # split a trailing region/state code that leaked into the city span,
    # e.g. "Brisbane QLD" (AU) or "Austin TX" (US)
    region: str | None = None
    if city and region is None:
        parts = city.rsplit(" ", 1)
        if len(parts) == 2 and 2 <= len(parts[1]) <= 3 and parts[1].isalpha():
            code = parts[1].casefold()
            for cand_iso, meta in COUNTRIES.items():
                if iso and cand_iso != iso:
                    continue
                if code in {r.casefold() for r in meta["regions"]}:
                    city, region = parts[0], parts[1].upper()
                    if iso is None and len(parts[1]) >= 2:
                        iso = cand_iso
                    break

    region = normalize_region(region_raw, iso) or region

    # Preliminary phone normalization to help country inference
    prelim_phones: list[dict[str, Any]] = []
    for sp in phone_spans:
        prelim_phones.append(normalize_phone(sp["text"], iso))

    if iso is None:
        iso = infer_country(
            city,
            post_raw,
            [p["number"] for p in prelim_phones if p.get("number")],
            region=region,
        )
    if iso is not None and region_raw and region_raw.strip():
        region = normalize_region(region_raw, iso) or region

    # If region_hint was missing or different, re-normalize phones with inferred iso
    phone_infos: list[dict[str, Any]] = []
    for sp in phone_spans:
        info = normalize_phone(sp["text"], iso)
        phone_infos.append(info)

    if iso is None:
        # try inferring from phone calling code if still unknown
        iso = infer_country(
            city, post_raw, [p["number"] for p in phone_infos if p.get("number")], region=region
        )

    if post_raw and re.fullmatch(r"\d{1,3}", post_raw.strip()):
        # implausible bare-number postcode token (e.g. a stray flat number)
        if flat is None:
            flat = post_raw.strip()
        post_raw = None
    postcode = normalize_postcode(post_raw, iso)

    if street:
        rec["street"] = street
    if house:
        rec["house"] = house
    if flat:
        rec["flat"] = flat
    if postcode:
        rec["postCode"] = postcode
        rec["zipCode"] = postcode
    if city:
        rec["city"] = city
    if region:
        rec["region"] = region
    if iso:
        rec["countryCode"] = iso
        rec["country"] = COUNTRIES[iso]["name"]

    numbers = []
    for info in phone_infos:
        num = info.get("number")
        if num and num not in numbers:
            numbers.append(num)
    if numbers:
        rec["phoneNumber"] = numbers[0]
        rec["phoneNumbers"] = numbers
        rec["phoneCountryCode"] = phone_infos[0].get("countryCode")
        rec["phoneType"] = phone_infos[0].get("type")

    # discard empty shells
    has_content = any(
        rec.get(k) not in (None, "", [])
        for k in (
            "firstName", "lastName", "phoneNumber", "street", "house", "flat",
            "postCode", "city", "region", "countryCode",
        )
    )
    return rec if has_content else None


def assemble_records(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans = merge_adjacent_spans(text, spans)
    addr_spans = [s for s in spans if s["type"] in ADDR_TYPES]
    phone_spans = [s for s in spans if s["type"] == "PHONE"]
    name_spans = [s for s in spans if s["type"] in NAME_TYPES]

    # company "name" values in JSON / JSON-LD are not persons
    org_names = _json_org_names(text)
    if org_names and name_spans:
        folded_org = [re.sub(r"\s+", " ", n).strip().casefold() for n in org_names]
        kept = []
        for s in name_spans:
            folded = re.sub(r"\s+", " ", s["text"]).strip().casefold()
            if any(folded and folded in org for org in folded_org):
                continue
            kept.append(s)
        name_spans = kept

    person_entities = _build_person_entities(name_spans, text)
    clusters = _build_address_clusters(addr_spans, text)
    records: list[dict[str, Any]] = []

    if clusters:
        phone_assign: list[list[dict[str, Any]]] = [[] for _ in clusters]
        person_assign: list[list[dict[str, Any]]] = [[] for _ in clusters]
        for sp in phone_spans:
            idx = _assign_nearest(sp["start"], sp["end"], clusters)
            phone_assign[idx].append(sp)
        for ent in person_entities:
            idx = _assign_nearest(ent["start"], ent["end"], clusters)
            person_assign[idx].append(ent)
        for cl, ph, pe in zip(clusters, phone_assign, person_assign):
            rec = _finalize_record(_cluster_to_raw(cl), ph, pe)
            if rec:
                records.append(rec)
    else:
        if person_entities:
            # merge genuine first/last fragments that sit next to each other in the
            # text (separated only by punctuation or a label, no phone in between)
            merged: list[dict[str, Any]] = []
            for ent in person_entities:
                if merged:
                    prev = merged[-1]
                    gap = ent["start"] - prev["end"]
                    has_phone_between = any(
                        prev["end"] <= sp["start"] < ent["start"] for sp in phone_spans
                    )
                    # only merge if the merge adds a missing field
                    adds = (
                        (prev.get("firstName") is None and ent.get("firstName"))
                        or (prev.get("lastName") is None and ent.get("lastName"))
                    )
                    if not has_phone_between and gap <= 40 and adds and prev.get("_merged") is None:
                        prev["firstName"] = prev.get("firstName") or ent.get("firstName")
                        prev["lastName"] = prev.get("lastName") or ent.get("lastName")
                        prev["end"] = ent["end"]
                        prev["_merged"] = True
                        continue
                merged.append(ent)
            phone_assign = [[] for _ in merged]
            for sp in phone_spans:
                idx = _assign_nearest(sp["start"], sp["end"], merged)
                phone_assign[idx].append(sp)
            for ent, ph in zip(merged, phone_assign):
                rec = _finalize_record({}, ph, [ent])
                if rec:
                    records.append(rec)
        elif phone_spans:
            rec = _finalize_record({}, phone_spans, [])
            if rec:
                records.append(rec)
    return records
