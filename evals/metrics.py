"""Scoring.

Per field, after normalisation:

  correct value                         -> TP
  wrong value (or unparseable)          -> FP, and also FN if a gold value exists
  no value where gold exists            -> FN
  no value where gold is null           -> TN (correct abstention)

Precision tells you how often you can trust a value the extractor gives you;
recall tells you how much it finds. For review workflows precision matters more:
a missing field costs the lawyer a few seconds, a wrong one can end up in a filing.

On top of that we check grounding: is the evidence quote actually in the document,
and does it contain the value? An ungrounded prediction is the closest thing we
have to a measurable hallucination.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .normalize import FIELDS, normalize, normalize_amount, normalize_date

_AMOUNT_CANDIDATES = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*万?元|[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+元整?"
)
_DATE_CANDIDATES = re.compile(
    r"\d{4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}\s*日?|[〇○零一二三四五六七八九十]{4}年[一二三四五六七八九十]{1,2}月[一二三四五六七八九十]{1,3}日"
)


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def is_present(value) -> bool:
    return value is not None and _squash(str(value)) != ""


def value_in_evidence(field: str, value, evidence: str) -> bool:
    if _squash(str(value)) in _squash(evidence):
        return True
    target = normalize(field, value)
    if target is None:
        return False
    if field == "amount":
        return any(normalize_amount(c) == target for c in _AMOUNT_CANDIDATES.findall(evidence))
    if field == "judgment_date":
        return any(normalize_date(c) == target for c in _DATE_CANDIDATES.findall(evidence))
    norm_evidence = normalize(field, evidence)
    return norm_evidence is not None and target in norm_evidence


def is_grounded(field: str, pred: dict, text: str) -> bool:
    evidence = pred.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        return False
    if evidence not in text:
        return False
    return value_in_evidence(field, pred.get("value"), evidence)


def score_doc(doc: dict, pred: dict) -> dict:
    """Per-field outcome for one document."""
    result = {}
    for f in FIELDS:
        g = normalize(f, doc["gold"][f])
        p_raw = pred.get(f, {}).get("value")
        present = is_present(p_raw)
        p = normalize(f, p_raw) if present else None
        if present:
            outcome = "tp" if (p is not None and p == g) else "fp"
        else:
            outcome = "fn" if g is not None else "tn"
        result[f] = {
            "outcome": outcome,
            "gold": g,
            "pred": p if p is not None else p_raw,
            "grounded": is_grounded(f, pred.get(f, {}), doc["text"]) if present else None,
        }
    return result


def _prf(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    # A wrong value is both a false positive and a missed gold value.
    fn_total = fn + c["fp_with_gold"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn_total) if tp + fn_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = tp + fp + fn + tn
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def aggregate(docs: list[dict], scored: list[dict]) -> dict:
    counts = {f: defaultdict(int) for f in FIELDS}
    grounded = present = 0
    doc_exact = 0
    by_slice: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    by_length: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    for doc, res in zip(docs, scored):
        all_ok = True
        for f in FIELDS:
            r = res[f]
            counts[f][r["outcome"]] += 1
            if r["outcome"] == "fp" and r["gold"] is not None:
                counts[f]["fp_with_gold"] += 1
            if r["grounded"] is not None:
                present += 1
                grounded += int(r["grounded"])
            ok = r["outcome"] in ("tp", "tn")
            all_ok &= ok
            length = "long" if doc["slice"].get("long") else "short"
            for table, key in ((by_slice, doc["slice"]["kind"]), (by_length, length)):
                cell = table[key][f]
                cell[0] += int(ok)
                cell[1] += 1
        doc_exact += int(all_ok)

    fields = {f: _prf(counts[f]) for f in FIELDS}
    return {
        "n_docs": len(docs),
        "fields": fields,
        "macro_f1": round(sum(v["f1"] for v in fields.values()) / len(FIELDS), 4),
        "doc_exact_match": round(doc_exact / len(docs), 4) if docs else 0.0,
        "grounded_rate": round(grounded / present, 4) if present else 0.0,
        "by_kind_accuracy": {
            k: {f: round(ok / n, 4) for f, (ok, n) in v.items()} for k, v in sorted(by_slice.items())
        },
        "by_length_accuracy": {
            k: {f: round(ok / n, 4) for f, (ok, n) in v.items()} for k, v in sorted(by_length.items())
        },
    }
