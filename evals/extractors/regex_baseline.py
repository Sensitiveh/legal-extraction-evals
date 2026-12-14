"""Regex baseline.

This is roughly what you would write in an afternoon before reaching for a model,
and it is the floor every model run has to beat. It is not meant to be clever, but
it isn't a straw man either: it looks for the amount after 判决如下 rather than
taking the first number in the document, and it reads the header line for the
case number. Its failures are the interesting part -- see README.
"""

from __future__ import annotations

import re

from ..normalize import FIELDS

CASE_RE = re.compile(r"[（(]\d{4}[）)][一-龥]{1,2}\d{2,4}[一-龥]{1,3}\d+号")
COURT_RE = re.compile(r"^\s*(\S+人民法院)\s*$", re.M)
PLAINTIFF_RE = re.compile(r"原告[：:]\s*([^。，,\n]+)")
DEFENDANT_RE = re.compile(r"被告[：:]\s*([^。，,\n]+)")
AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?\s*万?元)")
DATE_RE = re.compile(r"\d{4}年\d{1,2}月\d{1,2}日|[〇一二三四五六七八九]{4}年[一二三四五六七八九十]{1,2}月[一二三四五六七八九十]{1,3}日")


def _field(value: str | None, evidence: str | None = None) -> dict:
    return {"value": value, "evidence": evidence if evidence is not None else value}


def extract(text: str) -> dict:
    out = {f: _field(None) for f in FIELDS}

    if m := CASE_RE.search(text):
        out["case_number"] = _field(m.group(0))
    if m := COURT_RE.search(text):
        out["court"] = _field(m.group(1))
    if m := PLAINTIFF_RE.search(text):
        out["plaintiff"] = _field(m.group(1).strip(), m.group(0))
    if m := DEFENDANT_RE.search(text):
        out["defendant"] = _field(m.group(1).strip(), m.group(0))

    operative = text.split("判决如下", 1)[1] if "判决如下" in text else text
    if m := AMOUNT_RE.search(operative):
        out["amount"] = _field(m.group(1))

    # The judgment date is the last date in the document.
    dates = DATE_RE.findall(text)
    if dates:
        out["judgment_date"] = _field(dates[-1])

    return out
