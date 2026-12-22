"""Evaluate the trained model: entity spans + end-to-end field accuracy."""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from address_extract.pipeline import extract_records, load_model  # noqa: E402

FIELDS = [
    "firstName", "lastName", "phoneNumber", "street", "house", "flat",
    "postCode", "city", "region", "countryCode",
]


def _norm(v):
    if v is None:
        return None
    s = str(v).strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s+", " ", s).casefold()
    s = s.strip(" ,.;:-")
    return s or None


def field_f1(preds: list[dict], golds: list[dict]) -> dict:
    stats = {f: Counter() for f in FIELDS}
    for p, g in zip(preds, golds):
        for f in FIELDS:
            gv = _norm(g.get(f))
            pv = _norm(p.get(f))
            if gv is not None and pv is not None:
                if gv == pv:
                    stats[f]["tp"] += 1
                else:
                    stats[f]["fp"] += 1
                    stats[f]["fn"] += 1
            elif gv is not None:
                stats[f]["fn"] += 1
            elif pv is not None:
                stats[f]["fp"] += 1
    out = {}
    total_tp = total_fp = total_fn = 0
    for f in FIELDS:
        tp, fp, fn = stats[f]["tp"], stats[f]["fp"], stats[f]["fn"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[f] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}
        total_tp += tp
        total_fp += fp
        total_fn += fn
    prec = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    rec = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out["__overall__"] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": total_tp, "fp": total_fp, "fn": total_fn}
    return out


def _record_score(p: dict, g: dict) -> int:
    score = 0
    for f in FIELDS:
        pv, gv = _norm(p.get(f)), _norm(g.get(f))
        if pv and gv:
            if pv == gv:
                score += 1
        elif pv is None and gv is None:
            score += 0
    return score


def align_records(preds: list[dict], golds: list[dict]) -> list[tuple[dict, dict]]:
    """Greedy best-match alignment between predicted and gold records."""
    pairs: list[tuple[int, int, int]] = []
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            pairs.append((_record_score(p, g), i, j))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    matched: list[tuple[dict, dict]] = []
    for score, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        if score == 0 and len(preds) > 1 and len(golds) > 1:
            # allow alignment only if neither better match exists; still pair to penalize
            pass
        used_p.add(i)
        used_g.add(j)
        matched.append((preds[i], golds[j]))
    return matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "synthetic" / "test.jsonl")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results.json")
    ap.add_argument("--show-errors", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.test, encoding="utf-8") if l.strip()]
    if args.max_n:
        rows = rows[: args.max_n]

    model = load_model(model_dir=args.model_dir)
    print(f"model: {type(model).__name__}")

    t0 = time.time()
    single_preds, single_golds = [], []
    by_mode_preds: dict[str, list] = defaultdict(list)
    by_mode_golds: dict[str, list] = defaultdict(list)
    all_preds, all_golds = [], []
    errors = []
    n_records_pred = 0
    n_records_gold = 0
    exact_record_match = 0
    exact_lenient = 0
    cc_gold = cc_hit = cc_extra = 0
    phone_list_tp = phone_list_fp = phone_list_fn = 0
    n_gold_single = 0
    neg_fp_count = 0
    neg_total = 0

    for ex in rows:
        preds = extract_records(ex["text"], model=model)
        golds = ex["records"]
        if not golds:
            all_preds.append({"firstName": None})
            all_golds.append({})
            # for negatives count any predicted record as FP
            by_mode_preds[ex["mode"]].append({"_neg": True, "preds": len(preds)})
            by_mode_golds[ex["mode"]].append({"_neg": True, "preds": 0})
            neg_total += 1
            if preds:
                neg_fp_count += 1
                if len(errors) < args.show_errors:
                    errors.append(("neg_fp", ex["text"], preds))
            continue
        if len(golds) == 1:
            single_golds.append(golds[0])
            single_preds.append(preds[0] if preds else {})
            n_gold_single += 1
        matched = align_records(preds, golds)
        n_records_pred += len(preds)
        n_records_gold += len(golds)
        for p, g in matched:
            all_preds.append(p)
            all_golds.append(g)
            by_mode_preds[ex["mode"]].append(p)
            by_mode_golds[ex["mode"]].append(g)
            strict_ok = all(_norm(p.get(f)) == _norm(g.get(f)) for f in FIELDS)
            lenient_ok = all(
                _norm(p.get(f)) == _norm(g.get(f))
                for f in FIELDS
                if not (f == "countryCode" and _norm(g.get(f)) is None)
            )
            if strict_ok:
                exact_record_match += 1
            if lenient_ok:
                exact_lenient += 1
            if not lenient_ok and len(errors) < args.show_errors:
                errors.append(("mismatch", ex["text"][:400], p, g))
            # countryCode diagnostics
            if g.get("countryCode") is not None:
                cc_gold += 1
                if _norm(p.get("countryCode")) == _norm(g.get("countryCode")):
                    cc_hit += 1
            elif p.get("countryCode") is not None:
                cc_extra += 1
            # phone list set comparison
            gph = sorted(_norm(x) or "" for x in (g.get("phoneNumbers") or []))
            pph = sorted(_norm(x) or "" for x in (p.get("phoneNumbers") or []))
            if gph:
                if gph == pph:
                    phone_list_tp += 1
                else:
                    phone_list_fn += 1
                    if pph:
                        phone_list_fp += 1
            elif pph:
                phone_list_fp += 1
        if len(preds) == 0:
            # missed records count as FN
            for g in golds:
                all_preds.append({})
                all_golds.append(g)
                by_mode_preds[ex["mode"]].append({})
                by_mode_golds[ex["mode"]].append(g)

    elapsed = time.time() - t0
    print(f"examples={len(rows)} time={elapsed:.1f}s ({elapsed / len(rows) * 1000:.1f} ms/example) records pred/gold={n_records_pred}/{n_records_gold}")
    single = field_f1(single_preds, single_golds)
    print("\n== Single-record examples: field P/R/F1 ==")
    for f in FIELDS + ["__overall__"]:
        m = single[f]
        print(f"  {f:14s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  (tp={m['tp']} fp={m['fp']} fn={m['fn']})")
    all_m = field_f1(all_preds, all_golds)
    print("\n== All gold records: field P/R/F1 ==")
    for f in FIELDS + ["__overall__"]:
        m = all_m[f]
        print(f"  {f:14s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    print(f"\nExact full-record match (strict): {exact_record_match}/{n_records_gold} ({exact_record_match / max(1, n_records_gold) * 100:.1f}%)")
    print(f"Exact full-record match (ignoring extra inferred countryCode): {exact_lenient}/{n_records_gold} ({exact_lenient / max(1, n_records_gold) * 100:.1f}%)")
    print(f"countryCode recall when mentioned: {cc_hit}/{cc_gold} ({cc_hit / max(1, cc_gold) * 100:.1f}%); extra inferred on gold-missing records: {cc_extra}")
    p_prec = phone_list_tp / (phone_list_tp + phone_list_fp) if phone_list_tp + phone_list_fp else 0.0
    p_rec = phone_list_tp / (phone_list_tp + phone_list_fn) if phone_list_tp + phone_list_fn else 0.0
    print(f"Phone-number list exact match: P={p_prec:.3f} R={p_rec:.3f} F1={(2 * p_prec * p_rec / (p_prec + p_rec)) if p_prec + p_rec else 0:.3f}")
    print(f"Negative examples with any false positive: {neg_fp_count}/{neg_total}")

    # span-level (entity) metrics from model directly
    span_metrics = None
    if model is not None:
        from address_extract.tokenization import decode_bio_spans, tokenize_with_offsets
        from address_extract.utils import span_prf

        g_all, p_all = [], []
        by_mode_g = defaultdict(list)
        by_mode_p = defaultdict(list)
        for ex in rows:
            tokens = tokenize_with_offsets(ex["text"])
            labels = model.predict_words(ex["text"])
            pred_spans = decode_bio_spans(ex["text"], tokens, labels)
            g = [(a, b, e) for a, b, e in ex["spans"]]
            p = [(s["start"], s["end"], s["type"]) for s in pred_spans]
            g_all += g
            p_all += p
            by_mode_g[ex["mode"]] += g
            by_mode_p[ex["mode"]] += p
        overall = span_prf(g_all, p_all)
        per_type = {}
        for ent in sorted({e for _, _, e in g_all}):
            per_type[ent] = span_prf([s for s in g_all if s[2] == ent], [s for s in p_all if s[2] == ent])
        per_mode = {m: span_prf(by_mode_g[m], by_mode_p[m]) for m in by_mode_g}
        span_metrics = {"overall": overall, "per_type": per_type, "per_mode": per_mode}
        print("\n== Entity span metrics ==")
        print(f"  overall P={overall['precision']:.4f} R={overall['recall']:.4f} F1={overall['f1']:.4f}")
        for ent, m in per_type.items():
            print(f"  {ent:14s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
        print("  per mode:")
        for m, v in sorted(per_mode.items()):
            print(f"    {m:9s} F1={v['f1']:.4f} (gold={v['gold']})")

    result = {
        "examples": len(rows),
        "elapsed_s": elapsed,
        "records_pred": n_records_pred,
        "records_gold": n_records_gold,
        "exact_record_match": exact_record_match,
        "exact_record_match_lenient": exact_lenient,
        "countryCode_when_mentioned": {"hits": cc_hit, "gold": cc_gold, "extra_inferred": cc_extra},
        "phone_list": {"tp": phone_list_tp, "fp": phone_list_fp, "fn": phone_list_fn},
        "single_record_fields": single,
        "all_records_fields": all_m,
        "span_metrics": span_metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out}")
    if errors and args.show_errors:
        print("\n== Sample errors ==")
        for e in errors[: args.show_errors]:
            if e[0] == "neg_fp":
                print("NEG FP:", e[1][:200].replace("\n", " | "), "->", e[2])
            else:
                print("MODE:", e[1].replace("\n", " | "))
                print("  pred:", e[2])
                print("  gold:", e[3])


if __name__ == "__main__":
    main()
