"""Small shared helpers: JSONL loading and span-level P/R/F1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def span_set(spans: Sequence[tuple[int, int, str]]) -> set[tuple[int, int, str]]:
    return {(int(a), int(b), ent) for a, b, ent in spans}


def span_prf(gold: Sequence[tuple[int, int, str]], pred: Sequence[tuple[int, int, str]]) -> dict[str, float]:
    g = span_set(gold)
    p = span_set(pred)
    tp = len(g & p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "pred": len(p), "gold": len(g)}
