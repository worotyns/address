"""End-to-end extraction pipeline: arbitrary text -> contact records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .assemble import assemble_records

_MODELS: dict[str, Any] = {}


def load_model(model_dir: str | Path | None = None) -> Any:
    """Load (and cache) the tiny hashed-feature CRF tagger."""
    from .tiny import DEFAULT_TINY_DIR, TinyAddressModel

    d = Path(model_dir) if model_dir is not None else DEFAULT_TINY_DIR
    key = str(d)
    if key not in _MODELS:
        _MODELS[key] = TinyAddressModel(model_dir=d)
    return _MODELS[key]


def extract_records(
    text: str,
    *,
    model: Any = None,
    model_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Extract normalized teleaddress records from arbitrary text.

    Returns a list of record dicts. Each record has fields such as
    ``firstName``, ``lastName``, ``phoneNumber``, ``street``, ``house``,
    ``flat``, ``postCode``, ``zipCode``, ``city``, ``region``, ``country``,
    ``countryCode``. Missing fields are ``None`` (and ``phoneNumbers`` is a list).
    """
    if not text or not text.strip():
        return []
    if model is None:
        model = load_model(model_dir=model_dir)
    spans = model.predict_spans(text)
    return assemble_records(text, spans)


def extract(
    text: str,
    *,
    model: Any = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract and return ``{"records": [...]}`` plus the raw input text."""
    records = extract_records(text, model=model, model_dir=model_dir)
    return {"text": text, "records": records}
