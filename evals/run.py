"""Run an extractor over the dataset and write predictions, a summary and an error log.

    python -m evals.run --extractor regex --name regex
    LLM_API_KEY=... LLM_BASE_URL=https://api.deepseek.com LLM_MODEL=deepseek-v4-pro \
        python -m evals.run --extractor llm --prompt v2 --name deepseek-v2
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .extractors import regex_baseline
from .metrics import aggregate, score_doc
from .stats import bootstrap_ci
from .normalize import FIELDS


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_table(summary: dict) -> str:
    rows = ["| field | precision | recall | F1 | accuracy |", "|---|---|---|---|---|"]
    for f in FIELDS:
        m = summary["fields"][f]
        rows.append(f"| {f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['accuracy']:.3f} |")
    rows.append("")
    ci = summary.get("ci95", {})

    def with_ci(key: str, pct: bool = False) -> str:
        v = summary[key]
        fmt = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.3f}")
        return fmt(v) + (f" [{fmt(ci[key][0])}, {fmt(ci[key][1])}]" if key in ci else "")

    rows.append(f"macro F1 {with_ci('macro_f1')} · all six fields right {with_ci('doc_exact_match', True)}"
                f" · grounded {summary['grounded_rate']:.1%} · n={summary['n_docs']}")
    if ci:
        rows.append("(brackets: 95% bootstrap interval over documents)")
    cost = summary.get("cost")
    if cost:
        parts = [f"mean input {cost['mean_input_chars']:,} chars"]
        if "prompt_tokens" in cost:
            parts.append(f"{cost['prompt_tokens']:,} prompt + {cost['completion_tokens']:,} completion tokens")
        if "prompt_cache_hit_tokens" in cost and cost.get("prompt_tokens"):
            share = cost["prompt_cache_hit_tokens"] / cost["prompt_tokens"]
            parts.append(f"{share:.0%} of prompt tokens from cache")
        if "reasoning_tokens" in cost:
            parts.append(f"{cost['reasoning_tokens']:,} of completion spent reasoning")
        if "mean_steps" in cost:
            parts.append(f"{cost['mean_steps']} tool steps per document")
        if "latency_p50_s" in cost:
            parts.append(f"latency p50 {cost['latency_p50_s']:.2f}s / p95 {cost['latency_p95_s']:.2f}s")
        rows.append("cost: " + " · ".join(parts))
    return "\n".join(rows)


def explain(e: Exception) -> str:
    """Turn the usual setup mistakes into a sentence instead of a traceback."""
    import urllib.error

    if isinstance(e, urllib.error.HTTPError):
        hints = {401: "the API key was rejected -- check LLM_API_KEY",
                 402: "the account has no balance",
                 404: "wrong LLM_BASE_URL or LLM_MODEL",
                 429: "rate limited -- try --workers 1"}
        return f"HTTP {e.code}: {hints.get(e.code, e.reason)}"
    if isinstance(e, urllib.error.URLError):
        reason = str(e.reason)
        if "CERTIFICATE_VERIFY_FAILED" in reason:
            return ("SSL certificate check failed. On macOS with the python.org installer, run "
                    "'Install Certificates.command' in /Applications/Python 3.x/")
        return f"could not reach {reason} -- check LLM_BASE_URL and your network"
    return f"{type(e).__name__}: {e}"


def run_model(ex, docs: list[dict], workers: int) -> list[dict]:
    """Run a model extractor. One failed document becomes an empty prediction and
    is reported; it doesn't throw away the other 79. If every document fails, stop
    with the first reason, because that's a setup problem, not a result."""
    from .normalize import FIELDS

    def one(doc):
        try:
            return ex.extract(doc["text"], doc["id"]), None
        except Exception as e:  # noqa: BLE001 -- reported below
            return {f: {"value": None, "evidence": None} for f in FIELDS}, explain(e)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, docs))
    errors = [(d["id"], err) for d, (_, err) in zip(docs, results) if err]
    if errors and len(errors) == len(docs):
        raise SystemExit(f"every request failed. First error: {errors[0][1]}")
    for doc_id, err in errors[:5]:
        print(f"warning: {doc_id} failed and is scored as empty ({err})")
    if len(errors) > 5:
        print(f"warning: {len(errors) - 5} more documents failed")
    return [pred for pred, _ in results]


def usage_summary(docs: list[dict], preds: list[dict]) -> dict:
    """Tokens, characters sent and latency. Regex runs report characters only."""
    metas = [p.get("_meta") or {} for p in preds]
    chars = [m.get("input_chars") or len(d["text"]) for d, m in zip(docs, metas)]
    out = {"mean_input_chars": round(sum(chars) / len(chars)) if chars else 0}
    prompt = [m["usage"].get("prompt_tokens") for m in metas if m.get("usage")]
    completion = [m["usage"].get("completion_tokens") for m in metas if m.get("usage")]
    latency = sorted(m["latency_s"] for m in metas if m.get("latency_s") is not None)
    if prompt:
        out["prompt_tokens"] = sum(x or 0 for x in prompt)
        out["completion_tokens"] = sum(x or 0 for x in completion)
        # DeepSeek bills repeated prompt prefixes at a fraction of the price. For a
        # tool loop that resends its history every turn this changes the real cost a
        # lot, so report it when the API says.
        hits = [m["usage"].get("prompt_cache_hit_tokens") for m in metas if m.get("usage")]
        if any(h is not None for h in hits):
            out["prompt_cache_hit_tokens"] = sum(h or 0 for h in hits)
        reasoning = [((m["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"))
                     for m in metas if m.get("usage")]
        if any(r is not None for r in reasoning):
            out["reasoning_tokens"] = sum(r or 0 for r in reasoning)
    steps = [m["steps"] for m in metas if m.get("steps")]
    if steps:
        out["mean_steps"] = round(sum(steps) / len(steps), 2)
    if latency:
        out["latency_p50_s"] = latency[len(latency) // 2]
        out["latency_p95_s"] = latency[min(len(latency) - 1, int(len(latency) * 0.95))]
    return out


def error_log(docs: list[dict], scored: list[dict]) -> str:
    lines = ["# Errors", ""]
    for doc, res in zip(docs, scored):
        bad = [(f, r) for f, r in res.items() if r["outcome"] in ("fp", "fn")]
        if not bad:
            continue
        lines.append(f"## {doc['id']} ({doc['slice']['kind']}, amount as {doc['slice']['amount_style']}"
                     f"{', OCR noise' if doc['slice']['ocr_noise'] else ''})")
        for f, r in bad:
            tag = "wrong" if r["outcome"] == "fp" else "missed"
            ground = "" if r["grounded"] is None else (" · grounded" if r["grounded"] else " · NOT grounded")
            lines.append(f"- **{f}** {tag}: expected `{r['gold']}`, got `{r['pred']}`{ground}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["regex", "llm", "agent"], default="regex")
    ap.add_argument("--max-steps", type=int, default=10, help="tool-call budget per document (agent only)")
    ap.add_argument("--prompt", default="v2", help="prompt version under prompts/ (llm only)")
    ap.add_argument("--model", default=None, help="overrides LLM_MODEL")
    ap.add_argument("--context", choices=["full", "focused"], default="full",
                    help="what part of each judgment the model sees (llm only)")
    ap.add_argument("--data", type=Path, default=Path("data/judgments.jsonl"))
    ap.add_argument("--name", required=True, help="output folder under runs/")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="drop predictions that fail the structural checks in evals/verify.py")
    args = ap.parse_args()

    docs = load(args.data)[: args.limit]

    if args.extractor != "regex" and not os.environ.get("LLM_API_KEY"):
        raise SystemExit("LLM_API_KEY is not set. Run: export LLM_API_KEY=<your key>")

    if args.extractor == "regex":
        preds = [regex_baseline.extract(d["text"]) for d in docs]
        label = "regex"
    else:
        if args.extractor == "agent":
            from .extractors.agent import AgentExtractor
            ex = AgentExtractor(prompt_version=args.prompt, model=args.model, use_cache=not args.no_cache,
                                max_steps=args.max_steps)
        else:
            from .extractors.llm import LLMExtractor
            ex = LLMExtractor(prompt_version=args.prompt, model=args.model, use_cache=not args.no_cache,
                              context=args.context)
        preds = run_model(ex, docs, args.workers)
        label = ex.name

    dropped_counts: dict[str, int] = {}
    if args.verify:
        from .verify import verify
        verified = []
        for d, p in zip(docs, preds):
            vp, dropped = verify(p, d["text"])
            verified.append(vp)
            for reason in dropped.values():
                dropped_counts[reason] = dropped_counts.get(reason, 0) + 1
        preds = verified
        label += "+verify"

    scored = [score_doc(d, p) for d, p in zip(docs, preds)]
    summary = {"extractor": label, **aggregate(docs, scored)}
    summary["ci95"] = bootstrap_ci(docs, scored)
    summary["cost"] = usage_summary(docs, preds)
    if args.verify:
        summary["verifier_dropped"] = dropped_counts

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for d, p, s in zip(docs, preds, scored):
            f.write(json.dumps({"id": d["id"], "slice": d["slice"], "prediction": p, "score": s},
                               ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "errors.md").write_text(error_log(docs, scored), encoding="utf-8")

    print(f"{label} on {args.data} -> {out}/\n")
    print(format_table(summary))
    if args.verify:
        print("verifier dropped: " + (", ".join(f"{k} ×{v}" for k, v in sorted(dropped_counts.items())) or "nothing"))


if __name__ == "__main__":
    main()
