import json
from pathlib import Path

from evals.generate import generate, upper_amount
from evals.normalize import FIELDS, normalize_amount

DATA = Path(__file__).resolve().parents[1] / "data" / "judgments.jsonl"


def test_committed_dataset_matches_generator():
    committed = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    assert committed == generate()


def test_every_document_has_all_fields_and_a_header():
    for doc in generate():
        assert set(doc["gold"]) == set(FIELDS)
        assert doc["text"].startswith(doc["gold"]["court"])


def test_dismissed_judgments_have_no_amount():
    for doc in generate():
        if doc["slice"]["kind"] == "first_dismissed":
            assert doc["gold"]["amount"] is None


def test_upper_amount_round_trips():
    for n in (10_000, 1_280_000, 3_005, 2_000_050, 999_999):
        assert normalize_amount(upper_amount(n)) == f"{n}.00"


def test_long_documents_carry_distractors_after_the_signature():
    for doc in generate():
        if not doc["slice"]["long"]:
            continue
        body, appendix = doc["text"].split("书 记 员", 1)
        # the appendix quotes another judgment: a different case number and a later date line
        assert "附：参考类案" in appendix
        assert doc["gold"]["case_number"] not in appendix


def test_first_sixty_documents_are_stable_across_versions():
    # v0.1 results stay comparable: long documents are appended, never interleaved
    docs = generate()
    assert [d["id"] for d in docs[:60]] == [f"doc-{i:03d}" for i in range(1, 61)]
    assert not any(d["slice"]["long"] for d in docs[:60])
