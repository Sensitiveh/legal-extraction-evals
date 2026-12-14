from evals.generate import generate
from evals.sections import focused_context, split_sections


def _squash(s):
    return s.replace(" ", "").replace("（", "(").replace("）", ")")


def test_every_generated_document_splits():
    assert all(split_sections(d["text"]) is not None for d in generate())


def test_focused_context_keeps_every_answer_and_drops_the_appendix():
    for doc in generate():
        ctx = focused_context(doc["text"])
        for field in ("case_number", "court", "plaintiff", "defendant"):
            assert _squash(doc["gold"][field]) in _squash(ctx), (doc["id"], field)
        assert "附：参考类案" not in ctx


def test_focused_context_is_much_shorter_on_long_documents():
    long_docs = [d for d in generate() if d["slice"]["long"]]
    ratio = sum(len(focused_context(d["text"])) for d in long_docs) / sum(len(d["text"]) for d in long_docs)
    assert ratio < 0.2


def test_unrecognised_layout_falls_back_to_full_text():
    text = "这不是一份判决书。"
    assert focused_context(text) == text
