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
