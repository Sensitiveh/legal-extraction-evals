from evals.compare import paired_from_records
from evals.stats import bootstrap_ci, paired_bootstrap

from .test_metrics import DOC, perfect_prediction
from evals.metrics import score_doc


def _docs(n):
    return [dict(DOC, id=f"t-{i}") for i in range(n)]


def test_ci_collapses_when_every_document_is_identical():
    docs = _docs(20)
    scored = [score_doc(d, perfect_prediction()) for d in docs]
    ci = bootstrap_ci(docs, scored, n=200)
    assert ci["macro_f1"] == [1.0, 1.0]


def test_paired_bootstrap_detects_a_consistent_improvement():
    docs = _docs(30)
    good = [score_doc(d, perfect_prediction()) for d in docs]
    bad_pred = perfect_prediction()
    bad_pred["amount"] = {"value": "1元", "evidence": None}
    bad = [score_doc(d, bad_pred) for d in docs]
    res = paired_bootstrap(docs, bad, good, n=300)
    assert res["amount_f1"]["delta"] == 1.0
    assert res["amount_f1"]["p_not_better"] == 0.0


def test_paired_bootstrap_does_not_invent_a_difference():
    docs = _docs(30)
    same = [score_doc(d, perfect_prediction()) for d in docs]
    res = paired_bootstrap(docs, same, same, n=300)
    assert res["macro_f1"]["delta"] == 0.0
    assert res["macro_f1"]["p_not_better"] == 1.0


def test_no_paired_test_on_different_document_sets():
    a = [{"id": "x", "score": {}}]
    b = [{"id": "y", "score": {}}]
    assert paired_from_records(a, b) is None
