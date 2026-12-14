import pytest

from evals.normalize import cn_to_int, normalize_amount, normalize_case_number, normalize_date, normalize_text


@pytest.mark.parametrize("raw, expected", [
    ("一百二十", 120),
    ("壹佰贰拾捌万", 1_280_000),
    ("叁仟零伍", 3005),
    ("十二", 12),
    ("二〇二六", 2026),
    ("贰亿零伍万", 200_050_000),
])
def test_cn_to_int(raw, expected):
    assert cn_to_int(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("1,280,000元", "1280000.00"),
    ("1280000.00元", "1280000.00"),
    ("128万元", "1280000.00"),
    ("12.5万元", "125000.00"),
    ("人民币壹佰贰拾捌万元整", "1280000.00"),
    ("叁仟元伍角", "3000.50"),
    ("１２８万元", "1280000.00"),  # full-width digits from OCR
    (1280000, "1280000.00"),
    ("1280000", "1280000.00"),
    (None, None),
    ("", None),
    ("about a million", None),
])
def test_normalize_amount(raw, expected):
    assert normalize_amount(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("2026-03-14", "2026-03-14"),
    ("2026年3月14日", "2026-03-14"),
    ("2026.3.14", "2026-03-14"),
    ("二〇二六年三月十四日", "2026-03-14"),
    ("二○二六年十二月三十一日", "2026-12-31"),  # ○ instead of 〇, common in scans
    ("2026年13月1日", None),
    ("next Tuesday", None),
])
def test_normalize_date(raw, expected):
    assert normalize_date(raw) == expected


def test_case_number_ignores_width_and_ocr_spaces():
    assert normalize_case_number("（2026） 陕0113民初 4567 号") == normalize_case_number("(2026)陕0113民初4567号")


def test_party_label_is_stripped():
    assert normalize_text("被上诉人（原审原告）：西安某某科技有限公司。") == "西安某某科技有限公司"
