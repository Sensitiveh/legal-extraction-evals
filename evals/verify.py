"""Post-hoc verification: turn confident wrong answers into blanks.

Runs after any extractor, costs no model calls, and only ever removes values.
It never changes one. Each check encodes something a lawyer knows about where
a field lives in a judgment:

  grounded     the evidence quote is in the document and contains the value
  case_number  the quote is in the header, not a case cited in the body
  parties      the quote is in the header's party block, not a party named in
               a judgment quoted further down
  amount       the quote is in the operative part and on a line that orders a
               payment (支付/给付/偿还/返还), not on the court-fee line
  date         the quote is in the signature block, not a filing or hearing
               date, and not a date in an appendix

The trade is explicit: recall goes down, precision goes up. For a review tool
that's the right trade. A blank field gets filled by the lawyer; a wrong one
gets signed.
"""

from __future__ import annotations

import re

from .metrics import is_grounded, is_present
from .normalize import FIELDS
from .sections import section_spans

_PAYMENT_LINE = re.compile(r"支付|给付|偿还|返还")


def _occurrences(text: str, needle: str) -> list[int]:
    out, i = [], text.find(needle)
    while i >= 0:
        out.append(i)
        i = text.find(needle, i + 1)
    return out


def _in_span(text: str, evidence: str, span: tuple[int, int]) -> bool:
    a, b = span
    return any(a <= i and i + len(evidence) <= b for i in _occurrences(text, evidence))


def _line_containing(text: str, evidence: str, span: tuple[int, int]) -> str | None:
    a, b = span
    for i in _occurrences(text, evidence):
        if a <= i < b:
            start = text.rfind("\n", 0, i) + 1
            end = text.find("\n", i)
            return text[start: end if end >= 0 else len(text)]
    return None


def check(field: str, pred: dict, text: str, spans: dict | None) -> str | None:
    """Reason to drop this prediction, or None if it passes."""
    if not is_grounded(field, pred, text):
        return "ungrounded"
    if spans is None:
        return None  # unknown layout: only the grounding check applies
    ev = pred["evidence"]
    if field == "case_number" and not _in_span(text, ev, spans["header"]):
        return "case number not in header"
    if field in ("plaintiff", "defendant") and not _in_span(text, ev, spans["header"]):
        return "party not in header"
    if field == "amount":
        line = _line_containing(text, ev, spans["operative"])
        if line is None:
            return "amount not in operative part"
        if not _PAYMENT_LINE.search(line):
            return "amount not on a payment order"
    if field == "judgment_date" and not _in_span(text, ev, spans["signature"]):
        return "date not in signature block"
    return None


def verify(pred: dict, text: str) -> tuple[dict, dict[str, str]]:
    """Return (verified prediction, {field: reason} for every value dropped)."""
    spans = section_spans(text)
    out = dict(pred)
    dropped = {}
    for f in FIELDS:
        p = pred.get(f) or {}
        if not is_present(p.get("value")):
            continue
        reason = check(f, p, text, spans)
        if reason:
            out[f] = {"value": None, "evidence": p.get("evidence"), "dropped": reason}
            dropped[f] = reason
    return out, dropped
