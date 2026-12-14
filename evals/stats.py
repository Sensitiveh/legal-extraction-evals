"""Bootstrap confidence intervals and a paired comparison.

With 60 documents, one document flipping moves "all six right" by 1.7 points. A
prompt change that gains two points might be real or might be noise, and the
point estimate alone can't tell you which. So:

  * every run reports a 95% bootstrap interval for its headline numbers
  * comparing two runs on the same documents uses a *paired* bootstrap: resample
    documents, recompute both runs on the same resample, look at the difference.
    Pairing matters -- both runs see the same hard documents, so most of the
    variance cancels and real differences show up with far fewer samples.
"""

from __future__ import annotations

import random

from .metrics import aggregate

HEADLINE = ("macro_f1", "doc_exact_match", "grounded_rate")


def _headline(docs: list[dict], scored: list[dict]) -> dict[str, float]:
    s = aggregate(docs, scored)
    out = {k: s[k] for k in HEADLINE}
    out.update({f"{f}_f1": v["f1"] for f, v in s["fields"].items()})
    return out


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bootstrap_ci(docs: list[dict], scored: list[dict], n: int = 1000, seed: int = 0) -> dict:
    """95% percentile intervals for the headline metrics and per-field F1."""
    rng = random.Random(seed)
    idx = range(len(docs))
    samples: dict[str, list[float]] = {}
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        for k, v in _headline([docs[i] for i in pick], [scored[i] for i in pick]).items():
            samples.setdefault(k, []).append(v)
    return {k: [round(_percentile(v, 0.025), 4), round(_percentile(v, 0.975), 4)] for k, v in samples.items()}


def paired_bootstrap(docs: list[dict], base: list[dict], cand: list[dict],
                     n: int = 2000, seed: int = 0) -> dict:
    """Difference (candidate - base) with a 95% interval and a one-sided p-value.

    p is the share of resamples where the candidate is *not* better. Small p means
    the improvement is unlikely to be a lucky draw of documents.
    """
    assert len(docs) == len(base) == len(cand)
    rng = random.Random(seed)
    idx = range(len(docs))
    point_b, point_c = _headline(docs, base), _headline(docs, cand)
    deltas: dict[str, list[float]] = {k: [] for k in point_b}
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        d = [docs[i] for i in pick]
        hb = _headline(d, [base[i] for i in pick])
        hc = _headline(d, [cand[i] for i in pick])
        for k in deltas:
            deltas[k].append(hc[k] - hb[k])
    out = {}
    for k, ds in deltas.items():
        out[k] = {
            "delta": round(point_c[k] - point_b[k], 4),
            "ci95": [round(_percentile(ds, 0.025), 4), round(_percentile(ds, 0.975), 4)],
            "p_not_better": round(sum(1 for x in ds if x <= 0) / len(ds), 4),
        }
    return out
