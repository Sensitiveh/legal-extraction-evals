"""Normalisation for the six fields we score.

Scoring is exact match *after* normalisation. The point of this module is to make
"1,280,000元", "128万元" and "壹佰贰拾捌万元整" compare equal, without being so
lenient that a wrong value sneaks through. If something can't be parsed we return
None rather than guess -- an unparseable prediction should count as wrong, not as
a silent match.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

FIELDS = ("case_number", "court", "plaintiff", "defendant", "amount", "judgment_date")

_CN_DIGITS = {
    "零": 0, "〇": 0, "○": 0, "Ｏ": 0,
    "一": 1, "壹": 1, "二": 2, "贰": 2, "两": 2, "三": 3, "叁": 3,
    "四": 4, "肆": 4, "五": 5, "伍": 5, "六": 6, "陆": 6,
    "七": 7, "柒": 7, "八": 8, "捌": 8, "九": 9, "玖": 9,
}
_CN_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
_CN_BIG = {"万": 10**4, "萬": 10**4, "亿": 10**8}

_FULLWIDTH = str.maketrans(
    "０１２３４５６７８９（）：，．",
    "0123456789():,.",
)


def _clean(s: str) -> str:
    return re.sub(r"\s+", "", s.translate(_FULLWIDTH))


def cn_to_int(s: str) -> int:
    """Parse Chinese numerals, both 小写 (一百二十) and 大写 (壹佰贰拾).

    A string made only of digits with no units (e.g. the year 二〇二六) is read
    digit by digit, which is how dates are written in judgments.
    """
    if not s:
        raise ValueError("empty numeral")
    if all(ch in _CN_DIGITS for ch in s) and len(s) > 1:
        return int("".join(str(_CN_DIGITS[ch]) for ch in s))

    total = section = num = 0
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            section += (num or 1) * _CN_UNITS[ch]
            num = 0
        elif ch in _CN_BIG:
            section += num
            total += section * _CN_BIG[ch]
            section = num = 0
        else:
            raise ValueError(f"not a Chinese numeral: {ch!r} in {s!r}")
    return total + section + num


def _q(v: Decimal) -> str:
    return str(v.quantize(Decimal("0.01")))


def normalize_amount(raw) -> str | None:
    """Return the amount in yuan as a string with two decimals, e.g. '1280000.00'."""
    if raw is None:
        return None
    if isinstance(raw, (int, float, Decimal)) and not isinstance(raw, bool):
        return _q(Decimal(str(raw)))

    s = _clean(str(raw)).replace(",", "")
    s = re.sub(r"^(人民币|RMB|CNY|¥|￥)", "", s, flags=re.I)
    s = s.replace("整", "").replace("正", "")
    if not s:
        return None

    # Arabic, optionally in 万: 1280000 / 1280000.00 / 128万 / 12.5万元
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(万)?(?:元)?", s)
    if m:
        try:
            v = Decimal(m.group(1))
        except InvalidOperation:
            return None
        if m.group(2):
            v *= 10000
        return _q(v)

    # Chinese numerals: 壹佰贰拾捌万元 / 叁仟元伍角 / 一百二十万元
    m = re.fullmatch(r"([^元角分]+)(?:元|圆)?(?:([^元角分])角)?(?:([^元角分])分)?", s)
    if m:
        try:
            yuan = cn_to_int(m.group(1))
            jiao = _CN_DIGITS[m.group(2)] if m.group(2) else 0
            fen = _CN_DIGITS[m.group(3)] if m.group(3) else 0
        except (ValueError, KeyError):
            return None
        return _q(Decimal(yuan) + Decimal(jiao) / 10 + Decimal(fen) / 100)

    return None


def normalize_date(raw) -> str | None:
    """Return an ISO date, accepting the formats that actually show up in judgments."""
    if raw is None:
        return None
    s = _clean(str(raw))
    if not s:
        return None

    m = re.fullmatch(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?", s)
    if m:
        y, mo, d = (int(x) for x in m.groups())
    else:
        m = re.fullmatch(r"(.+?)年(.+?)月(.+?)日", s)
        if not m:
            return None
        try:
            y, mo, d = (cn_to_int(x) for x in m.groups())
        except ValueError:
            return None

    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1900 < y < 2100):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def normalize_case_number(raw) -> str | None:
    if raw is None:
        return None
    s = _clean(str(raw))
    s = s.replace("〔", "(").replace("〕", ")").replace("[", "(").replace("]", ")")
    return s or None


def normalize_text(raw) -> str | None:
    """Courts and party names: whitespace, width and trailing punctuation only."""
    if raw is None:
        return None
    s = _clean(str(raw))
    s = re.sub(r"^(原告|被告|上诉人|被上诉人)(\((原审原告|原审被告|一审原告|一审被告)\))?:", "", s)
    s = s.strip("，,。.;；:：")
    return s or None


NORMALIZERS = {
    "case_number": normalize_case_number,
    "court": normalize_text,
    "plaintiff": normalize_text,
    "defendant": normalize_text,
    "amount": normalize_amount,
    "judgment_date": normalize_date,
}


def normalize(field: str, value) -> str | None:
    return NORMALIZERS[field](value)
