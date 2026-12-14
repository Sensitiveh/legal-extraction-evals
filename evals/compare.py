"""Compare two runs and fail if the candidate regresses.

    python -m evals.compare baselines/regex.json runs/regex/summary.json --max-drop 0.0

Exit code 1 if any field's F1, the share of fully-correct documents, or the
grounded rate drops by more than --max-drop. This is the check that runs in CI:
a prompt or code change that quietly makes one field worse doesn't get merged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .normalize import FIELDS


def _delta(a: float, b: float) -> str:
    d = b - a
    if abs(d) < 1e-9:
        return "–"
    return f"{d:+.3f}"


def compare(base: dict, cand: dict, max_drop: float) -> tuple[str, list[str]]:
    rows = [f"| metric | {base.get('extractor', 'base')} | {cand.get('extractor', 'candidate')} | Δ |",
            "|---|---|---|---|"]
    failures = []

    def check(name: str, a: float, b: float) -> None:
        rows.append(f"| {name} | {a:.3f} | {b:.3f} | {_delta(a, b)} |")
        if a - b > max_drop + 1e-9:
            failures.append(f"{name} dropped from {a:.3f} to {b:.3f}")

    for f in FIELDS:
        check(f"{f} F1", base["fields"][f]["f1"], cand["fields"][f]["f1"])
    check("macro F1", base["macro_f1"], cand["macro_f1"])
    check("all six right", base["doc_exact_match"], cand["doc_exact_match"])
    check("grounded rate", base["grounded_rate"], cand["grounded_rate"])
    return "\n".join(rows), failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--max-drop", type=float, default=0.02)
    args = ap.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    table, failures = compare(base, cand, args.max_drop)
    print(table)
    if failures:
        print("\nRegression:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nNo regression.")


if __name__ == "__main__":
    main()
