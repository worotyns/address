#!/usr/bin/env python3
"""Export the tiny model + lexicons to JS-friendly assets for the pure-JS runtime.

Outputs (committed to the repo so the demo runs without any build step):
  web/js/generated/model.json     labels, dims, buckets, array layout
  web/js/generated/weights.bin    float16 tables + float32 head/CRF (little-endian)
  web/js/generated/lexicon.json   feature lexicons + country/postcode/city meta for normalization

Run via `npm run generate-js` (which picks the right Python) or directly:
  python scripts/export_js.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from address_extract.countries import (  # noqa: E402
    ALIAS_TO_ISO,
    CALLING_TO_ISO,
    COUNTRIES,
    ISO3_TO_ISO2,
    POSTCODE_FORMATS,
)
from address_extract.features import _JSON_KEY_ALIASES, BUCKET_SIZES, lexicon  # noqa: E402
from address_extract.normalize import POSTCODE_DIGITS_ONLY, city_index  # noqa: E402
from address_extract.tiny import DEFAULT_TINY_DIR  # noqa: E402

OUT_DIR = ROOT / "web" / "js" / "generated"

# order matters for weights.bin; JS reads it sequentially using `layout`
ARRAY_ORDER = [
    "word.emb", "char.emb", "ctx.emb", "feat.emb", "w1", "w2",
    "b1", "b2", "trans", "start", "end",
]


def export_model() -> None:
    meta = json.loads((DEFAULT_TINY_DIR / "meta.json").read_text(encoding="utf-8"))
    with np.load(DEFAULT_TINY_DIR / "tiny.npz") as npz:
        pieces: list[bytes] = []
        layout: dict[str, dict] = {}
        offset = 0
        for name in ARRAY_ORDER:
            arr = npz[name]
            if arr.dtype == np.float32:
                dtype = "f32"
                raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            else:
                dtype = "f16"
                raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            layout[name] = {
                "dtype": dtype,
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
            pieces.append(raw)
            offset += len(raw)

    (OUT_DIR / "weights.bin").write_bytes(b"".join(pieces))
    model_json = {
        "labels": meta["labels"],
        "buckets": meta["buckets"],
        "dims": meta["dims"],
        "hidden": meta["hidden"],
        "layout": layout,
    }
    (OUT_DIR / "model.json").write_text(
        json.dumps(model_json, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(f"weights.bin: {offset / 1024:.0f} KB, {len(ARRAY_ORDER)} arrays")


def export_lexicon() -> None:
    lex = lexicon()
    features = {
        "cities": sorted(lex.cities),
        "countries": sorted(lex.countries),
        "regions": sorted(lex.regions),
        "region_codes": sorted(lex.region_codes),
        "street_prefixes": sorted(lex.street_prefixes),
        "street_words": sorted(lex.street_words),
        "titles": sorted(lex.titles),
        "label_fields": {k: sorted(v) for k, v in lex.label_fields.items()},
        "first_names": sorted(lex.first_names),
        "last_names": sorted(lex.last_names),
        "company_words": sorted(lex.company_words),
        "company_suffixes": sorted(lex.company_suffixes),
        "units": sorted(lex.units),
        "pc_regex": {iso: rx.pattern for iso, rx in lex.pc_regex.items()},
        "pc_regex_flags": {iso: ("i" if rx.flags & re.IGNORECASE else "") for iso, rx in lex.pc_regex.items()},
        "pc_pair_regex": {
            iso: {"source": rx.pattern, "flags": ("i" if rx.flags & re.IGNORECASE else "")}
            for iso, rx in lex.pc_pair_regex.items()
        },
        "key_map": lex.key_map,
        "json_key_aliases": _JSON_KEY_ALIASES,
    }
    normalize = {
        "countries": {
            iso: {k: meta[k] for k in ("name", "iso3", "calling", "aliases", "regions", "style")}
            for iso, meta in COUNTRIES.items()
        },
        "alias_to_iso": ALIAS_TO_ISO,
        "iso3_to_iso2": ISO3_TO_ISO2,
        "calling_to_iso": CALLING_TO_ISO,
        "postcode_formats": {iso: {"label": desc, "pattern": rx} for iso, (desc, rx) in POSTCODE_FORMATS.items()},
        "postcode_digits_only": POSTCODE_DIGITS_ONLY,
        # sorted keys: city_index() insertion order depends on a set literal in normalize.py
        "city_index": {k: sorted(city_index()[k]) for k in sorted(city_index())},
    }
    payload = {"features": features, "normalize": normalize}
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (OUT_DIR / "lexicon.json").write_text(text, encoding="utf-8")
    print(f"lexicon.json: {len(text.encode('utf-8')) / 1024:.0f} KB")


def main() -> None:
    if not (DEFAULT_TINY_DIR / "tiny.npz").exists():
        raise SystemExit(f"model not found in {DEFAULT_TINY_DIR}; train it first (scripts/train_tiny.py)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_model()
    export_lexicon()
    total = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file())
    print(f"JS assets written to {OUT_DIR.relative_to(ROOT)} ({total / 1024:.0f} KB total)")


if __name__ == "__main__":
    main()
