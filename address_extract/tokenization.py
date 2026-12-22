"""Word tokenization with character offsets, BIO encoding and decoding."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

TOKEN_RE = re.compile(r"\w+(?:[.'’\-/]\w+)*|[^\s\w]", re.UNICODE)


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def spans_to_word_labels(
    text: str,
    spans: Sequence[tuple[int, int, str]],
) -> list[str]:
    """Convert char-level labelled spans into BIO labels aligned to word tokens.

    ``spans`` is a list of ``(start, end, entity_type)`` in character offsets.
    Spans must not overlap.
    """
    words = tokenize_with_offsets(text)
    word_labels = []
    for tok, s, e in words:
        label = None
        for a, b, ent in spans:
            if s >= a and e <= b:
                if label is not None and label != ent:
                    raise ValueError(f"conflicting spans for token {tok!r}")
                label = ent
                break
        word_labels.append(label or "O")

    # convert to BIO (contiguous same-entity token runs)
    bio = []
    prev = "O"
    for lab in word_labels:
        if lab == "O":
            bio.append("O")
        else:
            bio.append(f"{'I' if prev == lab else 'B'}-{lab}")
        prev = lab
    return bio


def bio_to_fields(tokens: Sequence[str], labels: Sequence[str]) -> list[tuple[str, str]]:
    """Decode BIO token labels into (entity_type, ' '.join(tokens)) pairs.

    Tokens are joined with single spaces unless they were originally adjacent
    without whitespace; for correct raw slices use :func:`decode_bio_spans`
    with the original text.
    """
    out = []
    cur_type = None
    cur_tokens: list[str] = []
    for tok, lab in zip(tokens, labels):
        if lab == "O":
            if cur_type is not None:
                out.append((cur_type, " ".join(cur_tokens)))
                cur_type = None
                cur_tokens = []
            continue
        prefix, _, ent = lab.partition("-")
        if prefix == "B" or ent != cur_type:
            if cur_type is not None:
                out.append((cur_type, " ".join(cur_tokens)))
            cur_type = ent
            cur_tokens = [tok]
        else:
            cur_tokens.append(tok)
    if cur_type is not None:
        out.append((cur_type, " ".join(cur_tokens)))
    return out


def decode_bio_spans(
    text: str,
    tokens: Sequence[tuple[str, int, int]],
    labels: Sequence[str],
) -> list[dict]:
    """Decode BIO token labels into spans with character offsets."""
    spans = []
    cur = None
    for (tok, s, e), lab in zip(tokens, labels):
        if lab == "O":
            if cur is not None:
                spans.append(cur)
                cur = None
            continue
        prefix, _, ent = lab.partition("-")
        if prefix == "B" or cur is None or cur["type"] != ent:
            if cur is not None:
                spans.append(cur)
            cur = {"type": ent, "start": s, "end": e}
        else:
            cur["end"] = e
    if cur is not None:
        spans.append(cur)
    for sp in spans:
        sp["text"] = text[sp["start"] : sp["end"]].strip()
    return spans


def tokens_after_bio_roundtrip(tokens: Sequence[str], labels: Sequence[str]) -> list[tuple[str, str]]:
    return list(zip(tokens, labels))
