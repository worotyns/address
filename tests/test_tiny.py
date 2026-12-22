from pathlib import Path

import pytest

from address_extract.features import BUCKET_SIZES, extract_features, fold, word_shape
from address_extract.tokenization import tokenize_with_offsets

ROOT = Path(__file__).resolve().parent.parent
TINY_DIR = ROOT / "models" / "address-tiny"


def test_weight_file_is_small():
    if not (TINY_DIR / "tiny.npz").exists():
        pytest.skip("tiny model not present")
    size = (TINY_DIR / "tiny.npz").stat().st_size
    assert size < 5 * 1024 * 1024, f"tiny.npz too large: {size} bytes"


def test_feature_folding_and_shape():
    assert fold("Marszałkowska") == "marszalkowska"
    assert fold("Łódź") == "lodz"
    assert fold("García") == "garcia"
    assert word_shape("00-001") == "dpd"
    assert word_shape("SW1A") == "XdX"


def test_feature_ids_stay_in_bucket_range():
    text = "ul. Marszałkowska 12/3, 00-001 Warszawa; tel. +48 22 123 45 67 — Łódź"
    tokens = tokenize_with_offsets(text)
    feats = extract_features(text, tokens)
    n = len(tokens)
    assert len(feats["word"]) == len(feats["char"]) == len(feats["ctx"]) == len(feats["feat"]) == n
    for w in feats["word"]:
        assert 1 <= w <= BUCKET_SIZES["word"]
    for row in feats["char"]:
        for i in row:
            assert 1 <= i <= BUCKET_SIZES["char"]
    for row in feats["ctx"]:
        for i in row:
            assert 1 <= i <= BUCKET_SIZES["ctx"]
    for row in feats["feat"]:
        for i in row:
            assert 1 <= i <= BUCKET_SIZES["feat"]


def test_empty_text_features():
    feats = extract_features("   ")
    assert feats == {"word": [], "char": [], "ctx": [], "feat": []}


@pytest.mark.parametrize(
    "text",
    [
        "Jan Kowalski, ul. Polna 5 m. 2, 31-001 Kraków, tel. 601 234 567",
        '{"@context":"https://schema.org","@type":"Organization","name":"Muster GmbH",'
        '"address":{"@type":"PostalAddress","streetAddress":"Bahnhofstraße 12","postalCode":"10115",'
        '"addressLocality":"Berlin","addressCountry":"DE"},"telephone":"+49 30 1234567"}',
        "ТОВ «Приклад», вул. Хрещатик 22, офіс 5, 01001 Київ, тел. +380 44 123 45 67",
    ],
)
def test_tiny_model_handles_basic_inputs(text):
    if not (TINY_DIR / "tiny.npz").exists():
        pytest.skip("tiny model not present")
    from address_extract.pipeline import extract_records
    from address_extract.tiny import TinyAddressModel

    model = TinyAddressModel()
    recs = extract_records(text, model=model)
    assert len(recs) >= 1
    assert any(r["city"] is not None and r["postCode"] is not None for r in recs)
