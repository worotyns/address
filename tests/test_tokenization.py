from address_extract.labels import LABELS
from address_extract.tokenization import (
    bio_to_fields,
    decode_bio_spans,
    spans_to_word_labels,
    tokenize_with_offsets,
)


def test_tokenize_offsets():
    text = "ul. Marszałkowska 12/3, 00-001 Warszawa"
    toks = tokenize_with_offsets(text)
    assert [t[0] for t in toks] == [
        "ul", ".", "Marszałkowska", "12/3", ",", "00-001", "Warszawa"
    ]
    for tok, s, e in toks:
        assert text[s:e] == tok


def test_spans_to_word_labels_bio():
    text = "ul. Marszałkowska 12, 00-001 Warszawa"
    spans = [
        (text.index("Marszałkowska"), text.index("Marszałkowska") + len("Marszałkowska"), "STREET"),
        (text.index("12, "), text.index("12, ") + 2, "HOUSE"),
        (text.index("00-001"), text.index("00-001") + 6, "POSTCODE"),
        (text.index("Warszawa"), len(text), "CITY"),
    ]
    labels = spans_to_word_labels(text, spans)
    assert labels == ["O", "O", "B-STREET", "B-HOUSE", "O", "B-POSTCODE", "B-CITY"]
    assert all(l == "O" or l in LABELS for l in labels)


def test_multiword_entity_uses_i_prefix():
    text = "Jana Pawła II 5"
    spans = [(0, len("Jana Pawła II"), "STREET"), (len("Jana Pawła II "), len(text), "HOUSE")]
    labels = spans_to_word_labels(text, spans)
    assert labels == ["B-STREET", "I-STREET", "I-STREET", "B-HOUSE"]


def test_decode_bio_spans_roundtrip():
    text = "Jan Kowalski, tel. +48 501 234 567"
    toks = tokenize_with_offsets(text)
    words = [t[0] for t in toks]
    labels = []
    in_phone = False
    for w in words:
        if w == "Jan":
            labels.append("B-FIRST_NAME")
        elif w == "Kowalski":
            labels.append("B-LAST_NAME")
        elif w == "+":
            in_phone = True
            labels.append("B-PHONE")
        elif w == "+48":
            in_phone = True
            labels.append("B-PHONE")
        elif in_phone:
            labels.append("I-PHONE")
        else:
            labels.append("O")
    spans = decode_bio_spans(text, toks, labels)
    assert spans[0]["type"] == "FIRST_NAME" and spans[0]["text"] == "Jan"
    assert spans[1]["type"] == "LAST_NAME" and spans[1]["text"] == "Kowalski"
    phone = [s for s in spans if s["type"] == "PHONE"]
    assert len(phone) == 1 and phone[0]["text"] == "+48 501 234 567"


def test_bio_to_fields():
    fields = bio_to_fields(
        ["Jan", "Kowalski", "ul.", "Polna", "5"],
        ["B-FIRST_NAME", "B-LAST_NAME", "O", "B-STREET", "B-HOUSE"],
    )
    assert fields == [
        ("FIRST_NAME", "Jan"),
        ("LAST_NAME", "Kowalski"),
        ("STREET", "Polna"),
        ("HOUSE", "5"),
    ]
