from evals.compare import compare
from evals.extractors.llm import parse_response
from evals.metrics import aggregate, is_grounded, score_doc
from evals.normalize import FIELDS

DOC = {
    "id": "t-1",
    "slice": {"kind": "first_award", "amount_style": "comma", "ocr_noise": False},
    "text": "某法院\n（2026）陕0113民初1号\n原告：甲公司。\n被告：乙公司。\n"
            "判决如下：被告支付原告货款1,280,000元。\n二〇二六年三月十四日",
    "gold": {
        "case_number": "（2026）陕0113民初1号",
        "court": "某法院",
        "plaintiff": "甲公司",
        "defendant": "乙公司",
        "amount": "1280000.00",
        "judgment_date": "2026-03-14",
    },
}


def perfect_prediction():
    ev = {
        "case_number": "（2026）陕0113民初1号",
        "court": "某法院",
        "plaintiff": "原告：甲公司",
        "defendant": "被告：乙公司",
        "amount": "货款1,280,000元",
        "judgment_date": "二〇二六年三月十四日",
    }
    vals = dict(DOC["gold"], amount=1280000)
    return {f: {"value": vals[f], "evidence": ev[f]} for f in FIELDS}


def test_perfect_prediction_scores_full_marks():
    s = aggregate([DOC], [score_doc(DOC, perfect_prediction())])
    assert s["macro_f1"] == 1.0
    assert s["doc_exact_match"] == 1.0
    assert s["grounded_rate"] == 1.0


def test_wrong_value_counts_against_precision_and_recall():
    pred = perfect_prediction()
    pred["amount"] = {"value": "1,000,000元", "evidence": "1,000,000元"}
    s = aggregate([DOC], [score_doc(DOC, pred)])
    assert s["fields"]["amount"]["precision"] == 0.0
    assert s["fields"]["amount"]["recall"] == 0.0
    assert s["doc_exact_match"] == 0.0


def test_abstaining_on_a_null_field_is_correct():
    doc = {**DOC, "gold": {**DOC["gold"], "amount": None}}
    pred = perfect_prediction()
    pred["amount"] = {"value": None, "evidence": None}
    r = score_doc(doc, pred)
    assert r["amount"]["outcome"] == "tn"


def test_quote_not_in_document_is_ungrounded():
    # Right value, invented quote: still flagged.
    pred = {"value": 1280000, "evidence": "判决被告支付1,280,000元"}
    assert not is_grounded("amount", pred, DOC["text"])


def test_quote_that_does_not_contain_the_value_is_ungrounded():
    pred = {"value": 2000000, "evidence": "货款1,280,000元"}
    assert not is_grounded("amount", pred, DOC["text"])


def test_parse_response_survives_bad_json():
    out = parse_response("Sure! Here you go: {not json")
    assert all(v["value"] is None for v in out.values())


def test_parse_response_reads_fenced_json():
    raw = '```json\n{"amount": {"value": 5, "evidence": "5元"}}\n```'
    assert parse_response(raw)["amount"] == {"value": 5, "evidence": "5元"}


def test_compare_flags_a_single_field_regression():
    base = aggregate([DOC], [score_doc(DOC, perfect_prediction())])
    worse = perfect_prediction()
    worse["judgment_date"] = {"value": "2026-03-01", "evidence": None}
    cand = aggregate([DOC], [score_doc(DOC, worse)])
    _, failures = compare(base, cand, max_drop=0.0)
    assert any("judgment_date" in f for f in failures)
