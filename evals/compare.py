"""Compare two runs and fail if the candidate regresses.

    python -m evals.compare baselines/regex.json runs/regex           # gate
    python -m evals.compare runs/llm-v1 runs/llm-v2 --max-drop 1      # is v2 really better?

Each argument is either a summary.json or a run directory. Exit code 1 if any
field's F1, the share of fully-correct documents, or the grounded rate drops by
more than --max-drop.

When both arguments are run directories over the same documents, the table also
shows a paired bootstrap: the 95% interval of the difference and how often the
candidate is not better across resamples. That's the column to read before
believing a small improvement.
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


def load_run(path: Path) -> tuple[dict, list[dict] | None]:
    """Return (summary, per-document records or None)."""
    if not path.exists():
        targets = {"llm-v1": "llm-v1", "llm-v2": "llm-v2", "llm-v2-focused": "llm-focused",
                   "agent-v2": "agent", "regex": "regex", "regex-verify": "regex-verify"}
        target = targets.get(path.name)
        hint = f" Run 'make {target}' first and check that it finished without errors." if target else ""
        raise SystemExit(f"{path} does not exist.{hint}")
    if path.is_dir():
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        pred_file = path / "predictions.jsonl"
        records = None
        if pred_file.exists():
            with pred_file.open(encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
        return summary, records
    return json.loads(path.read_text(encoding="utf-8")), None


def compare(base: dict, cand: dict, max_drop: float, paired: dict | None = None) -> tuple[str, list[str]]:
    head = f"| metric | {base.get('extractor', 'base')} | {cand.get('extractor', 'candidate')} | Δ |"
    sep = "|---|---|---|---|"
    if paired:
        head += " Δ 95% CI | p(not better) |"
        sep += "---|---|"
    rows = [head, sep]
    failures = []

    def check(name: str, key: str, a: float, b: float) -> None:
        row = f"| {name} | {a:.3f} | {b:.3f} | {_delta(a, b)} |"
        if paired and key in paired:
            lo, hi = paired[key]["ci95"]
            row += f" [{lo:+.3f}, {hi:+.3f}] | {paired[key]['p_not_better']:.3f} |"
        elif paired:
            row += " | |"
        rows.append(row)
        if a - b > max_drop + 1e-9:
            failures.append(f"{name} dropped from {a:.3f} to {b:.3f}")

    for f in FIELDS:
        check(f"{f} F1", f"{f}_f1", base["fields"][f]["f1"], cand["fields"][f]["f1"])
    check("macro F1", "macro_f1", base["macro_f1"], cand["macro_f1"])
    check("all six right", "doc_exact_match", base["doc_exact_match"], cand["doc_exact_match"])
    check("grounded rate", "grounded_rate", base["grounded_rate"], cand["grounded_rate"])
    return "\n".join(rows), failures


def paired_from_records(base_recs: list[dict], cand_recs: list[dict]) -> dict | None:
    from .stats import paired_bootstrap

    b = {r["id"]: r for r in base_recs}
    c = {r["id"]: r for r in cand_recs}
    ids = sorted(set(b) & set(c))
    if len(ids) != len(b) or len(ids) != len(c) or not ids:
        return None  # different document sets: a paired test would be meaningless
    docs = [{"slice": b[i].get("slice", {"kind": "all"})} for i in ids]
    return paired_bootstrap(docs, [b[i]["score"] for i in ids], [c[i]["score"] for i in ids])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path, help="summary.json or run directory")
    ap.add_argument("candidate", type=Path, help="summary.json or run directory")
    ap.add_argument("--max-drop", type=float, default=0.02)
    args = ap.parse_args()

    base, base_recs = load_run(args.baseline)
    cand, cand_recs = load_run(args.candidate)
    paired = paired_from_records(base_recs, cand_recs) if base_recs and cand_recs else None

    table, failures = compare(base, cand, args.max_drop, paired)
    print(table)
    cb, cc = base.get("cost") or {}, cand.get("cost") or {}
    for key, label in (("mean_input_chars", "mean input chars"), ("prompt_tokens", "prompt tokens"),
                       ("prompt_cache_hit_tokens", "  of which cache hits"),
                       ("completion_tokens", "completion tokens"), ("reasoning_tokens", "  of which reasoning"),
                       ("latency_p50_s", "latency p50 (s)"), ("latency_p95_s", "latency p95 (s)")):
        if key in cb and key in cc:
            print(f"{label}: {cb[key]:,} -> {cc[key]:,}")
    if paired:
        print("\nPaired bootstrap over documents (2,000 resamples). "
              "p(not better) below ~0.05 means the gain is unlikely to be noise.")
    if failures:
        print("\nRegression:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nNo regression.")


if __name__ == "__main__":
    main()
