from pathlib import Path

import pytest

from address_extract.pipeline import extract, extract_records, load_model

ROOT = Path(__file__).resolve().parent.parent
TINY_DIR = ROOT / "models" / "address-tiny"


@pytest.fixture(scope="module")
def model():
    if not (TINY_DIR / "tiny.npz").exists():
        pytest.skip("trained model not present")
    return load_model()


def test_empty_text(model):
    assert extract_records("", model=model) == []
    assert extract_records("   \n", model=model) == []


def test_simple_pl_address(model):
    text = "Jan Kowalski\nul. Marszałkowska 12/3\n00-001 Warszawa\ntel. 601 234 567"
    recs = extract_records(text, model=model)
    assert len(recs) == 1
    r = recs[0]
    assert r["firstName"] == "Jan"
    assert r["lastName"] == "Kowalski"
    assert r["street"] == "Marszałkowska"
    assert r["house"] == "12"
    assert r["flat"] == "3"
    assert r["postCode"] == "00-001"
    assert r["zipCode"] == "00-001"
    assert r["city"] == "Warszawa"
    assert r["countryCode"] == "PL"
    assert r["phoneNumber"] == "+48601234567"


def test_jsonld(model):
    text = (
        '{"@context": "https://schema.org", "@type": "LocalBusiness", '
        '"address": {"@type": "PostalAddress", "streetAddress": "ul. Polna 8", '
        '"postalCode": "31-001", "addressLocality": "Kraków", "addressCountry": "PL"}, '
        '"telephone": "+48 12 345 67 89"}'
    )
    recs = extract_records(text, model=model)
    assert any(
        r.get("city") == "Kraków" and r.get("postCode") == "31-001" and r.get("street") == "Polna"
        for r in recs
    )


def test_negative_text(model):
    text = "Zamówienie nr 12345 z dnia 12.05.2024. NIP: 1234567890. Dziękujemy!"
    assert extract_records(text, model=model) == []


def test_extract_returns_records_wrapper(model):
    res = extract("tel. +48 601 234 567", model=model)
    assert res["text"].startswith("tel.")
    assert res["records"][0]["phoneNumber"] == "+48601234567"


def test_load_model_returns_tiny_model():
    if not (TINY_DIR / "tiny.npz").exists():
        pytest.skip("tiny model not present")
    m = load_model()
    assert type(m).__name__ == "TinyAddressModel"
