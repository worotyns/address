"""Evaluate on the hand-written realistic set (data/real/handwritten.jsonl)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from address_extract.pipeline import extract_records, load_model  # noqa: E402

from evaluate_model import FIELDS, _norm, align_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "real" / "handwritten.jsonl")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    model = load_model(model_dir=args.model_dir)
    print(f"model: {type(model).__name__}")

    stats = {f: Counter() for f in FIELDS}
    phone_stats = Counter()
    neg_fp = 0
    exact = 0
    total_rec = 0
    for ex in rows:
        preds = extract_records(ex["text"], model=model)
        golds = ex["records"]
        if not golds:
            if preds:
                neg_fp += 1
                print("NEG FP:", ex["text"][:80].replace("\n", " | "), "->", preds)
            continue
        if not preds:
            print("MISSED:", ex["text"][:100].replace("\n", " | "))
        golds = [dict(g) for g in golds]
        for g in golds:
            if g.get("phoneNumber") is None and g.get("phoneNumbers"):
                g["phoneNumber"] = g["phoneNumbers"][0]
        matched = align_records(preds, golds)
        total_rec += len(golds)
        for p, g in matched:
            ok = True
            for f in FIELDS:
                gv, pv = _norm(g.get(f)), _norm(p.get(f))
                if gv is not None and pv is not None:
                    if gv == pv:
                        stats[f]["tp"] += 1
                    else:
                        stats[f]["fp"] += 1
                        stats[f]["fn"] += 1
                        ok = False
                elif gv is not None:
                    stats[f]["fn"] += 1
                    ok = False
                elif pv is not None:
                    stats[f]["fp"] += 1
                    ok = False
            # phone lists
            gph = sorted(_norm(x) for x in g.get("phoneNumbers", []))
            pph = sorted(_norm(x) for x in (p.get("phoneNumbers") or []))
            if gph:
                if gph == pph:
                    phone_stats["tp"] += 1
                else:
                    phone_stats["fn"] += 1
                    if pph:
                        phone_stats["fp"] += 1
            elif pph:
                phone_stats["fp"] += 1
            if ok:
                exact += 1
            if args.verbose and not ok:
                print("=" * 70)
                print(ex["text"][:300].replace("\n", " | "))
                print("PRED:", {k: p.get(k) for k in FIELDS if p.get(k)})
                print("GOLD:", {k: g.get(k) for k in FIELDS if g.get(k)})

    print(f"\nHandwritten set: {len(rows)} examples, {total_rec} gold records, exact records {exact}/{total_rec}")
    print(f"Negative examples with false positives: {neg_fp}")
    print("\nField P/R/F1 (records aligned):")
    ttp = tfp = tfn = 0
    for f in FIELDS:
        tp, fp, fn = stats[f]["tp"], stats[f]["fp"], stats[f]["fn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"  {f:14s} P={prec:.3f} R={rec:.3f} F1={f1:.3f} (tp={tp} fp={fp} fn={fn})")
        ttp += tp
        tfp += fp
        tfn += fn
    prec = ttp / (ttp + tfp) if ttp + tfp else 0.0
    rec = ttp / (ttp + tfn) if ttp + tfn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"  {'OVERALL':14s} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
    tp, fp, fn = phone_stats["tp"], phone_stats["fp"], phone_stats["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    print(f"\nPhone-number lists exact match: P={prec:.3f} R={rec:.3f} F1={2 * prec * rec / (prec + rec) if prec + rec else 0:.3f}")


if __name__ == "__main__":
    main()
