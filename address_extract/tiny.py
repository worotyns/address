"""Pure-NumPy runtime for the tiny hashed-feature CRF tagger.

No PyTorch needed at inference: the whole model is a handful of small embedding
tables + a one-hidden-layer MLP + a 23x23 BIO-constrained CRF, stored as a
single compressed ``.npz`` (~2-3 MB in float16).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .features import extract_features
from .tokenization import decode_bio_spans, tokenize_with_offsets

DEFAULT_TINY_DIR = Path(__file__).resolve().parent.parent / "models" / "address-tiny"


class TinyAddressModel:
    """Token tagger: hashed embeddings → MLP → BIO-constrained CRF (NumPy only)."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_TINY_DIR
        meta_path = self.model_dir / "meta.json"
        npz_path = self.model_dir / "tiny.npz"
        if not meta_path.exists() or not npz_path.exists():
            raise FileNotFoundError(f"tiny model not found in {self.model_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as npz:
            arrays = {k: npz[k] for k in npz.files}
        self._setup(arrays, meta)

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> "TinyAddressModel":
        obj = cls.__new__(cls)
        obj.model_dir = None
        obj._setup(arrays, meta)
        return obj

    def _setup(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self.meta = meta
        self.labels: list[str] = list(meta["labels"])
        self.num_labels = len(self.labels)
        self.hidden = int(meta["hidden"])
        self.ew = np.ascontiguousarray(arrays["word.emb"], dtype=np.float32)
        self.ec = np.ascontiguousarray(arrays["char.emb"], dtype=np.float32)
        self.ex = np.ascontiguousarray(arrays["ctx.emb"], dtype=np.float32)
        self.ef = np.ascontiguousarray(arrays["feat.emb"], dtype=np.float32)
        self.w1 = np.ascontiguousarray(arrays["w1"], dtype=np.float32)
        self.b1 = np.ascontiguousarray(arrays["b1"], dtype=np.float32)
        self.w2 = np.ascontiguousarray(arrays["w2"], dtype=np.float32)
        self.b2 = np.ascontiguousarray(arrays["b2"], dtype=np.float32)
        self.trans = np.ascontiguousarray(arrays["trans"], dtype=np.float32)
        self.start = np.ascontiguousarray(arrays["start"], dtype=np.float32)
        self.end = np.ascontiguousarray(arrays["end"], dtype=np.float32)

    # -- forward -------------------------------------------------------------
    def _emissions(self, feats: dict[str, Any]) -> np.ndarray:
        n = len(feats["word"])
        if n == 0:
            return np.zeros((0, self.num_labels), dtype=np.float32)

        idx_t = np.intp  # int32 on wasm32 (Pyodide), int64 on 64-bit hosts
        ew = self.ew[np.asarray(feats["word"], dtype=idx_t)]

        char_lists = feats["char"]
        char_lens = np.fromiter((len(x) for x in char_lists), dtype=idx_t, count=n)
        if char_lens.sum() > 0:
            cflat = np.fromiter((i for x in char_lists for i in x), dtype=idx_t)
            cidx = np.repeat(np.arange(n, dtype=idx_t), char_lens)
            ec_sum = np.zeros((n, self.ec.shape[1]), dtype=np.float32)
            np.add.at(ec_sum, cidx, self.ec[cflat])
            ec = ec_sum / np.maximum(char_lens, 1).astype(np.float32)[:, None]
        else:
            ec = np.zeros((n, self.ec.shape[1]), dtype=np.float32)

        ctx_lists = feats["ctx"]
        ctx_lens = np.fromiter((len(x) for x in ctx_lists), dtype=idx_t, count=n)
        ex_sum = np.zeros((n, self.ex.shape[1]), dtype=np.float32)
        if ctx_lens.sum() > 0:
            xflat = np.fromiter((i for x in ctx_lists for i in x), dtype=idx_t)
            xidx = np.repeat(np.arange(n, dtype=idx_t), ctx_lens)
            np.add.at(ex_sum, xidx, self.ex[xflat])

        feat_lists = feats["feat"]
        feat_lens = np.fromiter((len(x) for x in feat_lists), dtype=idx_t, count=n)
        ef_sum = np.zeros((n, self.ef.shape[1]), dtype=np.float32)
        if feat_lens.sum() > 0:
            fflat = np.fromiter((i for x in feat_lists for i in x), dtype=idx_t)
            fidx = np.repeat(np.arange(n, dtype=idx_t), feat_lens)
            np.add.at(ef_sum, fidx, self.ef[fflat])

        x = np.concatenate([ew, ec, ex_sum, ef_sum], axis=1)
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        return h @ self.w2 + self.b2

    def _viterbi(self, logits: np.ndarray) -> list[int]:
        t_len = logits.shape[0]
        if t_len == 0:
            return []
        n_labels = self.num_labels
        trans = self.trans
        score = self.start + logits[0]
        back = np.zeros((t_len, n_labels), dtype=np.int8)
        cols = np.arange(n_labels)
        for t in range(1, t_len):
            cand = score[:, None] + trans
            prev = cand.argmax(axis=0)
            score = cand[prev, cols] + logits[t]
            back[t] = prev
        score = score + self.end
        cur = int(score.argmax())
        out = [0] * t_len
        out[t_len - 1] = cur
        for t in range(t_len - 1, 0, -1):
            cur = int(back[t, cur])
            out[t - 1] = cur
        return out

    # -- public API ------------------------------------------------------------
    def predict_words(self, text: str) -> list[str]:
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return []
        feats = extract_features(text, tokens)
        logits = self._emissions(feats)
        ids = self._viterbi(logits)
        return [self.labels[i] for i in ids]

    def predict_spans(self, text: str) -> list[dict[str, Any]]:
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return []
        feats = extract_features(text, tokens)
        logits = self._emissions(feats)
        ids = self._viterbi(logits)
        labels = [self.labels[i] for i in ids]
        return decode_bio_spans(text, tokens, labels)
