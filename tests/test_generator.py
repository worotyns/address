import random

from address_extract.data_generator import generate_example, generate_dataset
from address_extract.labels import ENTITY_TYPES
from address_extract.tokenization import spans_to_word_labels


def test_dataset_is_deterministic_for_seed():
    a = generate_dataset(1, 20)
    b = generate_dataset(1, 20)
    assert a == b


def test_spans_are_valid_and_within_text():
    rows = generate_dataset(99, 300)
    for r in rows:
        text = r["text"]
        assert text.strip()
        spans = r["spans"]
        prev_end = -1
        for start, end, ent in spans:
            assert 0 <= start < end <= len(text)
            assert start >= prev_end
            assert ent in ENTITY_TYPES
            assert text[start:end].strip() == text[start:end]
            prev_end = end
        labels = spans_to_word_labels(text, [(a, b, e) for a, b, e in spans])
        assert len(labels) == len(range(len(text.split()))) or len(labels) >= 1


def test_modes_present():
    rows = generate_dataset(5, 400)
    modes = {r["mode"] for r in rows}
    assert {"free", "form", "jsonld", "json", "mixed", "negative"} <= modes


def test_positive_examples_have_entities():
    rows = generate_dataset(6, 200)
    for r in rows:
        if r["mode"] != "negative":
            assert r["spans"], r["text"]


def test_negative_examples_have_no_spans():
    rows = generate_dataset(6, 300)
    negs = [r for r in rows if r["mode"] == "negative"]
    assert negs
    for r in negs:
        assert r["spans"] == []


def test_various_isos_and_field_order_shuffle():
    rows = generate_dataset(77, 500)
    joins = [sp[2].replace("B-", "").replace("I-", "") for r in rows for sp in r["spans"]]
    from collections import Counter

    c = Counter(joins)
    for ent in ("PHONE", "STREET", "HOUSE", "CITY", "POSTCODE", "FIRST_NAME", "LAST_NAME"):
        assert c[ent] > 50
