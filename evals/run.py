"""Run an extractor over the dataset and write predictions, a summary and an error log.

    python -m evals.run --extractor regex --name regex
    LLM_API_KEY=... LLM_BASE_URL=https://api.deepseek.com/v1 LLM_MODEL=deepseek-chat \
        python -m evals.run --extractor llm --prompt v2 --name deepseek-v2
"""

from __future__ import annotations

import argparse
import json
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
        if "mean_steps" in cost:
            parts.append(f"{cost['mean_steps']} tool steps per document")
        if "latency_p50_s" in cost:
            parts.append(f"latency p50 {cost['latency_p50_s']:.2f}s / p95 {cost['latency_p95_s']:.2f}s")
        rows.append("cost: " + " · ".join(parts))
    return "\n".join(rows)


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
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            preds = list(pool.map(lambda d: ex.extract(d["text"], d["id"]), docs))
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
