"""Train the tiny hashed-feature CRF token tagger (webxtract-style, no transformer).

Model: hashed embeddings (word identity, char 2-4-grams, ±2 neighbour word/shape,
categorical lexicon/shape/gap features) -> one-hidden-layer MLP -> BIO-constrained
linear-chain CRF. Trained with PyTorch on CPU, exported as float16 ``.npz`` and run
by the pure-NumPy runtime in ``address_extract/tiny.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from address_extract.features import BUCKET_SIZES, extract_features  # noqa: E402
from address_extract.labels import LABEL2ID, LABELS  # noqa: E402
from address_extract.tiny import TinyAddressModel  # noqa: E402
from address_extract.utils import load_jsonl, span_prf  # noqa: E402
from address_extract.tokenization import (  # noqa: E402
    decode_bio_spans,
    spans_to_word_labels,
    tokenize_with_offsets,
)

DIMS = {"word": 24, "char": 12, "ctx": 12, "feat": 12}
NEG = -1e9


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def featurize(rows: list[dict]) -> list[dict]:
    out = []
    for ex in rows:
        text = ex["text"]
        tokens = tokenize_with_offsets(text)
        if not tokens:
            continue
        labels = spans_to_word_labels(text, [(int(a), int(b), e) for a, b, e in ex["spans"]])
        feats = extract_features(text, tokens)
        out.append(
            {
                "word": feats["word"],
                "char": feats["char"],
                "ctx": feats["ctx"],
                "feat": feats["feat"],
                "labels": [LABEL2ID[l] for l in labels],
                "text": text,
                "spans": ex["spans"],
            }
        )
    return out


def make_batch(items: list[dict]) -> dict[str, torch.Tensor]:
    B = len(items)
    lengths = [len(it["word"]) for it in items]
    T = max(lengths)

    word_idx = torch.zeros(B * T, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.bool)

    def bag(lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids: list[int] = []
        tok: list[int] = []
        counts = torch.zeros(B * T, dtype=torch.float32)
        for b, seq in enumerate(lists):
            for t, lst in enumerate(seq):
                flat_pos = b * T + t
                if lst:
                    ids.extend(lst)
                    tok.extend([flat_pos] * len(lst))
                    counts[flat_pos] = len(lst)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(tok, dtype=torch.long),
            counts,
        )

    for b, it in enumerate(items):
        n = len(it["word"])
        word_idx[b * T : b * T + n] = torch.tensor(it["word"], dtype=torch.long)
        labels[b, :n] = torch.tensor(it["labels"], dtype=torch.long)
        mask[b, :n] = True

    char_ids, char_tok, char_cnt = bag([it["char"] for it in items])
    ctx_ids, ctx_tok, ctx_cnt = bag([it["ctx"] for it in items])
    feat_ids, feat_tok, feat_cnt = bag([it["feat"] for it in items])
    return {
        "B": B,
        "T": T,
        "word_idx": word_idx,
        "labels": labels,
        "mask": mask,
        "char_ids": char_ids,
        "char_tok": char_tok,
        "char_cnt": char_cnt,
        "ctx_ids": ctx_ids,
        "ctx_tok": ctx_tok,
        "ctx_cnt": ctx_cnt,
        "feat_ids": feat_ids,
        "feat_tok": feat_tok,
        "feat_cnt": feat_cnt,
    }


class BucketBatcher:
    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0, mega: int = 40):
        self.lengths = lengths
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.mega = mega

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        idx.sort(key=lambda i: self.lengths[i])
        batches = [idx[i : i + self.batch_size] for i in range(0, len(idx), self.batch_size)]
        for i in range(0, len(batches), self.mega):
            chunk = batches[i : i + self.mega]
            self.rng.shuffle(chunk)
            batches[i : i + self.mega] = chunk
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TinyCRF(nn.Module):
    def __init__(self, sizes: dict[str, int], dims: dict[str, int], hidden: int, num_labels: int):
        super().__init__()
        self.word = nn.Embedding(sizes["word"] + 1, dims["word"], padding_idx=0)
        self.char = nn.Embedding(sizes["char"] + 1, dims["char"], padding_idx=0)
        self.ctx = nn.Embedding(sizes["ctx"] + 1, dims["ctx"], padding_idx=0)
        self.feat = nn.Embedding(sizes["feat"] + 1, dims["feat"], padding_idx=0)
        for emb in (self.word, self.char, self.ctx, self.feat):
            with torch.no_grad():
                emb.weight[0].zero_()
        in_dim = sum(dims.values())
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, num_labels)
        self.drop = nn.Dropout(0.15)

        trans_mask = torch.zeros(num_labels, num_labels, dtype=torch.bool)
        start_mask = torch.zeros(num_labels, dtype=torch.bool)
        for j, lab in enumerate(LABELS):
            if lab.startswith("I-"):
                ent = lab[2:]
                start_mask[j] = True
                allowed = {"B-" + ent, "I-" + ent}
                for i, prev in enumerate(LABELS):
                    if prev not in allowed:
                        trans_mask[i, j] = True
        self.register_buffer("trans_mask", trans_mask)
        self.register_buffer("start_mask", start_mask)
        self.trans = nn.Parameter(torch.zeros(num_labels, num_labels))
        self.start = nn.Parameter(torch.zeros(num_labels))
        self.end = nn.Parameter(torch.zeros(num_labels))

    def eff_trans(self) -> torch.Tensor:
        return self.trans.masked_fill(self.trans_mask, NEG)

    def eff_start(self) -> torch.Tensor:
        return self.start.masked_fill(self.start_mask, NEG)

    def _bag(self, ids, tok, cnt, emb: nn.Embedding, B: int, T: int, mode: str) -> torch.Tensor:
        flat = emb(ids) if ids.numel() else emb.weight.new_zeros((0, emb.embedding_dim))
        out = flat.new_zeros((B * T, emb.embedding_dim))
        if ids.numel():
            out.index_add_(0, tok, flat)
        if mode == "mean":
            out = out / cnt.clamp(min=1).unsqueeze(1)
        return out.view(B, T, emb.embedding_dim)

    def emissions(self, batch: dict) -> torch.Tensor:
        B, T = batch["B"], batch["T"]
        ew = self.word(batch["word_idx"]).view(B, T, -1)
        ec = self._bag(batch["char_ids"], batch["char_tok"], batch["char_cnt"], self.char, B, T, "mean")
        ex = self._bag(batch["ctx_ids"], batch["ctx_tok"], batch["ctx_cnt"], self.ctx, B, T, "sum")
        ef = self._bag(batch["feat_ids"], batch["feat_tok"], batch["feat_cnt"], self.feat, B, T, "sum")
        x = torch.cat([ew, ec, ex, ef], dim=-1)
        h = torch.relu(self.w1(self.drop(x)))
        return self.w2(self.drop(h))

    def nll(self, batch: dict) -> tuple[torch.Tensor, int]:
        emit = self.emissions(batch)
        B, T, L = emit.shape
        labels = batch["labels"]
        mask = batch["mask"]
        safe = labels.clamp(min=0)
        trans = self.eff_trans()
        start = self.eff_start()

        gold = start[safe[:, 0]] + emit[:, 0, :].gather(1, safe[:, 0:1]).squeeze(1)
        for t in range(1, T):
            m = mask[:, t].float()
            gold = gold + m * (
                trans[safe[:, t - 1], safe[:, t]]
                + emit[:, t, :].gather(1, safe[:, t : t + 1]).squeeze(1)
            )
        last_idx = mask.long().sum(dim=1) - 1
        gold = gold + self.end[safe.gather(1, last_idx.unsqueeze(1)).squeeze(1)]

        alpha = start.unsqueeze(0) + emit[:, 0, :]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0), dim=1) + emit[:, t, :]
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        logz = torch.logsumexp(alpha + self.end.unsqueeze(0), dim=1)

        n_tokens = int(mask.sum().item())
        return (logz - gold).sum() / max(1, n_tokens), n_tokens


def export_arrays(model: TinyCRF) -> dict[str, np.ndarray]:
    def f32(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().float().numpy()

    def f16(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().float().numpy().astype(np.float16)

    return {
        "word.emb": f16(model.word.weight),
        "char.emb": f16(model.char.weight),
        "ctx.emb": f16(model.ctx.weight),
        "feat.emb": f16(model.feat.weight),
        "w1": f16(model.w1.weight.T),  # [D, H]
        "b1": f32(model.w1.bias),
        "w2": f16(model.w2.weight.T),  # [H, L]
        "b2": f32(model.w2.bias),
        "trans": f32(model.eff_trans()),
        "start": f32(model.eff_start()),
        "end": f32(model.end),
    }


def make_meta(hidden: int, sizes: dict[str, int], dims: dict[str, int], metrics: dict | None = None) -> dict:
    meta = {
        "format": "address-tiny-crf-v1",
        "labels": LABELS,
        "buckets": sizes,
        "dims": dims,
        "hidden": hidden,
    }
    if metrics:
        meta["dev"] = metrics
    return meta


def eval_spans(core: TinyAddressModel, examples: list[dict], max_eval: int | None = None) -> dict:
    if max_eval:
        examples = examples[:max_eval]
    g_all: list[tuple[int, int, str]] = []
    p_all: list[tuple[int, int, str]] = []
    for ex in examples:
        text = ex["text"]
        tokens = tokenize_with_offsets(text)
        if not tokens:
            continue
        feats = extract_features(text, tokens)
        logits = core._emissions(feats)
        ids = core._viterbi(logits)
        labels = [core.labels[i] for i in ids]
        pred = decode_bio_spans(text, tokens, labels)
        p_all.extend((s["start"], s["end"], s["type"]) for s in pred)
        g_all.extend((int(a), int(b), e) for a, b, e in ex["spans"])
    overall = span_prf(g_all, p_all)
    per_type = {}
    for ent in sorted({e for _, _, e in g_all} | {e for _, _, e in p_all}):
        per_type[ent] = span_prf([s for s in g_all if s[2] == ent], [s for s in p_all if s[2] == ent])
    return {
        "f1": round(overall["f1"], 4),
        "precision": round(overall["precision"], 4),
        "recall": round(overall["recall"], 4),
        "per_type": {k: round(v["f1"], 4) for k, v in per_type.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "synthetic" / "train.jsonl")
    ap.add_argument("--dev", type=Path, default=ROOT / "data" / "synthetic" / "dev.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "address-tiny")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-dev", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(6)

    train_rows = load_jsonl(args.train)
    dev_rows = load_jsonl(args.dev)
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    print(f"train rows: {len(train_rows)}  dev rows: {len(dev_rows)}", flush=True)

    t0 = time.time()
    train_items = featurize(train_rows)
    print(f"featurized train: {len(train_items)} examples in {time.time() - t0:.1f}s", flush=True)
    lengths = [len(it["word"]) for it in train_items]
    print(f"tokens: {sum(lengths):,}  longest: {max(lengths)}  mean: {sum(lengths) / len(lengths):.1f}", flush=True)

    model = TinyCRF(BUCKET_SIZES, DIMS, args.hidden, len(LABELS))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)

    no_decay = ["bias", ".start", ".end", ".trans"]
    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        (nodecay_params if any(nd in name for nd in no_decay) else decay_params).append(p)
    optim = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1e-4}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
    )
    total_steps = len(BucketBatcher(lengths, args.batch_size)) * args.epochs
    warmup = max(20, int(0.04 * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    best_f1 = -1.0
    best_state: dict[str, np.ndarray] | None = None
    best_metrics: dict | None = None
    history = []
    step = 0
    args.out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        batcher = BucketBatcher(lengths, args.batch_size, seed=args.seed + epoch)
        running = 0.0
        n_steps = 0
        seen_tokens = 0
        for batch_idx in batcher:
            batch = make_batch([train_items[i] for i in batch_idx])
            for g in optim.param_groups:
                g["lr"] = lr_at(step)
            optim.zero_grad(set_to_none=True)
            loss, n_tok = model.nll(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            step += 1
            running += float(loss.item())
            n_steps += 1
            seen_tokens += n_tok
            if n_steps % 60 == 0:
                print(
                    f"  epoch {epoch} step {n_steps}/{len(batcher)} loss={running / n_steps:.4f} "
                    f"elapsed={time.time() - t_ep:.0f}s",
                    flush=True,
                )

        model.eval()
        arrays = export_arrays(model)
        core = TinyAddressModel.from_arrays(arrays, make_meta(args.hidden, BUCKET_SIZES, DIMS))
        t_eval = time.time()
        metrics = eval_spans(core, dev_rows, max_eval=args.max_dev)
        print(
            f"epoch {epoch}: train_nll={running / max(1, n_steps):.4f} dev_f1={metrics['f1']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"epoch_time={time.time() - t_ep:.1f}s eval={time.time() - t_eval:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_nll": running / max(1, n_steps), "dev": metrics})

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_state = arrays
            best_metrics = metrics
            np.savez_compressed(args.out / "tiny.npz", **best_state)
            meta = make_meta(args.hidden, BUCKET_SIZES, DIMS, best_metrics)
            meta["epoch"] = epoch
            meta["best_dev_f1"] = best_f1
            (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"  saved best tiny model -> {args.out} (dev F1 {best_f1:.4f})", flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    size_kb = sum(p.stat().st_size for p in args.out.glob("*")) / 1024
    print(f"best dev F1: {best_f1:.4f}; output dir {args.out} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
