"""Split a judgment into the parts that matter for extraction.

A 判决书 has a stable skeleton even when the facts section runs to pages:

  header      court, document title, case number, party blocks
  operative   from 判决如下 to the end of the orders and costs
  signature   judges, the judgment date, the clerk

Everything else (claims, evidence, findings, appendices) is where the
distractors live. `focused_context` keeps only the three parts above, which is
the cheapest form of context engineering: don't make the model find the needle,
hand it the right part of the haystack.

The split is deliberately simple and falls back to the full text if the
skeleton isn't found, so a weird document costs tokens, not accuracy.
"""

from __future__ import annotations

import re

_SIGNATURE_START = re.compile(r"^\s*审\s*判\s*长", re.M)
_CLERK = re.compile(r"^\s*书\s*记\s*员.*$", re.M)
_PARTY_LINE = re.compile(r"^(原告|被告|上诉人|被上诉人)[^。\n]{0,8}[：:]")


def section_spans(text: str) -> dict[str, tuple[int, int]] | None:
    """Character offsets (start, end) of header, operative part and signature."""
    lines = text.split("\n")

    # Header: everything up to and including the last party line at the top.
    header_end = None
    for i, line in enumerate(lines[:25]):
        if _PARTY_LINE.match(line.strip()):
            header_end = i
    if header_end is None:
        return None
    header_len = len("\n".join(lines[: header_end + 1]))

    op_start = text.find("判决如下")
    sig = _SIGNATURE_START.search(text)
    clerk = _CLERK.search(text, sig.start()) if sig else None
    if op_start < 0 or not sig or not clerk or op_start > sig.start():
        return None

    # Start the operative part at the beginning of its line, so the statute
    # being applied stays attached to the orders.
    line_start = text.rfind("\n", 0, op_start) + 1
    return {
        "header": (0, header_len),
        "operative": (line_start, sig.start()),
        "signature": (sig.start(), clerk.end()),
    }


def split_sections(text: str) -> dict[str, str] | None:
    spans = section_spans(text)
    if spans is None:
        return None
    return {k: text[a:b].strip() for k, (a, b) in spans.items()}


def focused_context(text: str) -> str:
    parts = split_sections(text)
    if parts is None:
        return text
    return "\n\n……\n\n".join([parts["header"], parts["operative"], parts["signature"]])
