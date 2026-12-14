import pytest

from evals.extractors import agent as agent_mod
from evals.extractors import regex_baseline
from evals.extractors.agent import AgentExtractor
from evals.generate import generate
from evals.metrics import score_doc
from evals.verify import verify

from .fakes import HeuristicAgentClient

DOCS = generate()


def _first(kind=None, long=None):
    for d in DOCS:
        if (kind is None or d["slice"]["kind"] == kind) and (long is None or d["slice"]["long"] == long):
            return d
    raise LookupError


def test_court_fee_on_a_dismissed_case_is_dropped():
    doc = _first(kind="first_dismissed")
    pred = regex_baseline.extract(doc["text"])
    assert pred["amount"]["value"] is not None  # regex picks the fee
    _, dropped = verify(pred, doc["text"])
    assert dropped["amount"] == "amount not on a payment order"


def test_date_from_the_appendix_is_dropped():
    doc = _first(long=True)
    pred = regex_baseline.extract(doc["text"])
    _, dropped = verify(pred, doc["text"])
    assert dropped.get("judgment_date") == "date not in signature block"


def test_invented_quote_is_dropped():
    doc = DOCS[0]
    pred = {"court": {"value": doc["gold"]["court"], "evidence": "本院认为" + doc["gold"]["court"]}}
    _, dropped = verify(pred, doc["text"])
    assert dropped == {"court": "ungrounded"}


def test_verifier_never_removes_a_correct_well_quoted_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod, "CACHE_DIR", tmp_path)
    ex = AgentExtractor(client=HeuristicAgentClient())
    for doc in DOCS:
        pred = ex.extract(doc["text"], doc["id"])
        before = score_doc(doc, pred)
        _, dropped = verify(pred, doc["text"])
        for field in dropped:
            assert before[field]["outcome"] != "tp", (doc["id"], field, dropped[field])


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d["id"])
def test_regex_plus_verifier_makes_no_confident_mistakes(doc):
    pred, _ = verify(regex_baseline.extract(doc["text"]), doc["text"])
    for field, r in score_doc(doc, pred).items():
        assert r["outcome"] != "fp", (field, r)
