"""Generate the synthetic judgment set.

Every party, court case and number in here is made up. I wrote the templates from
the structure of real 民事判决书 (header, parties, claims, findings, 判决如下, costs,
signature block), and deliberately kept the things that broke extraction for us in
practice:

  * the claimed amount appears before the awarded amount, and court fees after it
  * the filing date (立案) is written in Arabic numerals, the judgment date at the
    end is written in Chinese numerals
  * in appeals the parties are labelled 上诉人/被上诉人, and the "plaintiff" we want
    is whoever was 原审原告, which is not always the appellant
  * dismissed claims: there is no awarded amount, and the right answer is null
  * scanned/OCR'd copies with stray spaces inside the case number

Run `python -m evals.generate` to rebuild data/judgments.jsonl. The output is
deterministic for a given seed; tests check that the committed file matches.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

DEFAULT_SEED = 20261214
DEFAULT_N = 60

# (province, first-instance court, court code, appeal court, appeal code)
COURTS = [
    ("陕", "陕西省西安市雁塔区人民法院", "陕0113", "陕西省西安市中级人民法院", "陕01"),
    ("陕", "陕西省西安市未央区人民法院", "陕0112", "陕西省西安市中级人民法院", "陕01"),
    ("陕", "陕西省西安市长安区人民法院", "陕0116", "陕西省西安市中级人民法院", "陕01"),
    ("粤", "广东省深圳市南山区人民法院", "粤0305", "广东省深圳市中级人民法院", "粤03"),
    ("粤", "广东省深圳市福田区人民法院", "粤0304", "广东省深圳市中级人民法院", "粤03"),
    ("沪", "上海市浦东新区人民法院", "沪0115", "上海市第一中级人民法院", "沪01"),
    ("京", "北京市朝阳区人民法院", "京0105", "北京市第三中级人民法院", "京03"),
]

CITIES = {"陕": "西安", "粤": "深圳", "沪": "上海", "京": "北京"}
WORDS = ["恒信", "博远", "启明", "华拓", "锦程", "云帆", "众诚", "鼎和", "泰丰", "睿达",
         "长衡", "瀚海", "嘉禾", "立方", "青石", "宏图", "安澜", "致远", "汇通", "明德"]
INDUSTRIES = ["科技", "商贸", "建材", "物流", "信息技术", "餐饮管理", "设备租赁", "文化传媒"]
SURNAMES = list("王李张刘陈杨赵黄周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾")
GIVEN = list("伟芳娜敏静丽强磊军洋勇艳杰涛明超秀霞平刚桂英华慧建国志红")

DISPUTES = [
    ("买卖合同纠纷", "货款", "{p}与{d}签订《购销合同》，约定{d}向{p}采购{goods}"),
    ("借款合同纠纷", "借款本金", "{d}向{p}借款，并出具《借条》一份"),
    ("房屋租赁合同纠纷", "租金", "{p}与{d}签订《房屋租赁合同》，约定{d}承租{p}所有的商铺"),
    ("服务合同纠纷", "服务费", "{p}与{d}签订《技术服务合同》，约定{p}为{d}提供{service}"),
]
GOODS = ["钢材", "办公设备", "建筑材料", "电子元器件", "包装材料"]
SERVICES = ["软件开发服务", "系统运维服务", "广告投放服务", "数据处理服务"]

CN_DIGIT = "〇一二三四五六七八九"
CN_UPPER = "零壹贰叁肆伍陆柒捌玖"


def company(rng: random.Random, prov: str) -> str:
    return f"{CITIES[prov]}{rng.choice(WORDS)}{rng.choice(INDUSTRIES)}有限公司"


def person(rng: random.Random) -> str:
    return rng.choice(SURNAMES) + "".join(rng.choice(GIVEN) for _ in range(rng.choice([1, 2])))


def party(rng: random.Random, prov: str) -> str:
    return company(rng, prov) if rng.random() < 0.7 else person(rng)


def cn_date(d: date, zero: str = "〇") -> str:
    """二〇二六年三月十四日. Real judgments (and their OCR) mix 〇 and ○ for zero."""
    def small(n: int) -> str:
        if n < 10:
            return CN_DIGIT[n]
        tens, ones = divmod(n, 10)
        return ("" if tens == 1 else CN_DIGIT[tens]) + "十" + (CN_DIGIT[ones] if ones else "")
    year = "".join(CN_DIGIT[int(c)] for c in str(d.year)).replace("〇", zero)
    return f"{year}年{small(d.month)}月{small(d.day)}日"


def ar_date(d: date) -> str:
    return f"{d.year}年{d.month}月{d.day}日"


def upper_amount(n: int) -> str:
    """Integer yuan to 大写, e.g. 1280000 -> 壹佰贰拾捌万元整."""
    units = ["", "拾", "佰", "仟"]

    def four(x: int) -> str:
        out, zero = "", False
        for i in range(3, -1, -1):
            dgt = x // 10**i % 10
            if dgt == 0:
                zero = bool(out)
            else:
                if zero:
                    out += "零"
                    zero = False
                out += CN_UPPER[dgt] + units[i]
        return out

    wan, rest = divmod(n, 10000)
    s = ""
    if wan:
        s += four(wan) + "万"
        if rest and rest < 1000:
            s += "零"
    s += four(rest)
    return s + "元整"


def fmt_amount(rng: random.Random, n: int, style: str) -> str:
    if style == "comma":
        return f"{n:,}元"
    if style == "plain":
        return f"{n}.00元"
    if style == "wan" and n % 10000 == 0:
        return f"{n // 10000}万元"
    if style == "upper":
        return f"{n:,}元（大写：人民币{upper_amount(n)}）"
    return f"{n:,}元"


def ocr_noise(rng: random.Random, s: str) -> str:
    """Insert the kind of spaces a bad scan leaves in a case number."""
    chars = list(s)
    for _ in range(rng.randint(1, 3)):
        chars.insert(rng.randint(1, len(chars) - 1), " ")
    return "".join(chars)


def make_doc(rng: random.Random, idx: int) -> dict:
    prov, court1, code1, court2, code2 = rng.choice(COURTS)
    dispute, money_word, fact_tpl = rng.choice(DISPUTES)

    kind = rng.choices(["first_award", "appeal_modified", "first_dismissed"], [0.55, 0.27, 0.18])[0]
    noisy = rng.random() < 0.3
    amount_style = rng.choice(["comma", "plain", "wan", "upper"])

    plaintiff, defendant = party(rng, prov), party(rng, prov)
    while defendant == plaintiff:
        defendant = party(rng, prov)

    facts = fact_tpl.format(p=plaintiff, d=defendant, goods=rng.choice(GOODS), service=rng.choice(SERVICES))

    claim = rng.randrange(5, 400) * 10000 + rng.choice([0, 0, 0, rng.randrange(1, 9999)])
    if amount_style == "wan":
        claim = claim // 10000 * 10000
    awarded = claim if rng.random() < 0.4 else int(claim * rng.choice([0.5, 0.6, 0.75, 0.8, 0.9]))
    if amount_style == "wan":
        awarded = max(10000, awarded // 10000 * 10000)
    fee = max(50, int(claim * 0.006) + rng.randrange(0, 900))

    year = 2026
    filed = date(year, 1, 5) + timedelta(days=rng.randrange(0, 150))
    hearing = filed + timedelta(days=rng.randrange(20, 60))
    judged = hearing + timedelta(days=rng.randrange(7, 45))

    seq1 = rng.randrange(100, 9999)
    case1 = f"（{year if kind != 'appeal_modified' else year - 1}）{code1}民初{seq1}号"

    lines: list[str] = []
    if kind == "appeal_modified":
        seq2 = rng.randrange(100, 3999)
        case_no = f"（{year}）{code2}民终{seq2}号"
        court = court2
        appellant_is_defendant = rng.random() < 0.7
        if appellant_is_defendant:
            p_label = ("上诉人（原审被告）", defendant), ("被上诉人（原审原告）", plaintiff)
        else:
            p_label = ("上诉人（原审原告）", plaintiff), ("被上诉人（原审被告）", defendant)
        header_case = ocr_noise(rng, case_no) if noisy else case_no
        lines += [court, "民 事 判 决 书", header_case, ""]
        lines += [f"{p_label[0][0]}：{p_label[0][1]}。", f"{p_label[1][0]}：{p_label[1][1]}。", ""]
        lines.append(
            f"上诉人{p_label[0][1]}因与被上诉人{p_label[1][1]}{dispute}一案，不服{court1}{case1}"
            f"民事判决，向本院提起上诉。本院于{ar_date(filed)}立案后，依法组成合议庭，"
            f"于{ar_date(hearing)}公开开庭进行了审理。本案现已审理终结。"
        )
        # The appeal changes the first-instance award in the appellant's favour.
        first_award = int(claim * rng.choice([0.7, 0.8, 0.9]))
        if amount_style == "wan":
            first_award = first_award // 10000 * 10000
        if appellant_is_defendant:
            awarded = min(awarded, first_award)
            if awarded == first_award:
                awarded = int(first_award * 0.8)
        else:
            awarded = max(awarded, first_award)
            if awarded == first_award:
                awarded = claim
        if amount_style == "wan":
            awarded = max(10000, awarded // 10000 * 10000)
        lines.append(
            f"{plaintiff}向一审法院起诉请求：判令{defendant}支付{money_word}{fmt_amount(rng, claim, 'comma')}"
            f"及逾期付款利息。一审法院判决：{defendant}支付{plaintiff}{money_word}"
            f"{fmt_amount(rng, first_award, 'comma')}。"
        )
        fix = "一审认定的部分款项缺乏证据支持" if appellant_is_defendant else "一审对部分已到期款项未予支持不当"
        lines.append(f"本院经审理查明：{facts}。{fix}，本院予以纠正。")
        lines.append("")
        lines.append("综上所述，上诉人的上诉请求部分成立。依照《中华人民共和国民事诉讼法》第一百七十七条第一款第二项之规定，判决如下：")
        lines.append(f"一、撤销{court1}{case1}民事判决；")
        lines.append(
            f"二、{defendant}于本判决生效之日起十日内支付{plaintiff}{money_word}"
            f"{fmt_amount(rng, awarded, amount_style)}；"
        )
        lines.append(f"三、驳回{plaintiff}的其他诉讼请求。")
        lines.append(f"二审案件受理费{fee:,}元，由{defendant}负担。")
        lines.append("本判决为终审判决。")
        gold_amount = awarded
    else:
        case_no = case1
        court = court1
        header_case = ocr_noise(rng, case_no) if noisy else case_no
        lines += [court, "民 事 判 决 书", header_case, ""]
        lines += [f"原告：{plaintiff}。", f"被告：{defendant}。", ""]
        lines.append(
            f"原告{plaintiff}与被告{defendant}{dispute}一案，本院于{ar_date(filed)}立案后，"
            f"依法适用普通程序，于{ar_date(hearing)}公开开庭进行了审理。本案现已审理终结。"
        )
        lines.append(
            f"原告{plaintiff}向本院提出诉讼请求：1.判令被告支付{money_word}"
            f"{fmt_amount(rng, claim, 'comma')}；2.本案诉讼费用由被告负担。"
        )
        lines.append(f"本院经审理认定事实如下：{facts}。")
        lines.append("")
        if kind == "first_award":
            lines.append("依照《中华人民共和国民法典》第五百七十七条之规定，判决如下：")
            lines.append(
                f"一、被告{defendant}于本判决生效之日起十日内支付原告{plaintiff}{money_word}"
                f"{fmt_amount(rng, awarded, amount_style)}；"
            )
            lines.append(f"二、驳回原告{plaintiff}的其他诉讼请求。")
            gold_amount = awarded
        else:
            lines.append("原告提交的证据不足以证明其主张，依照《中华人民共和国民事诉讼法》第六十七条之规定，判决如下：")
            lines.append(f"驳回原告{plaintiff}的全部诉讼请求。")
            gold_amount = None
        lines.append(f"案件受理费{fee:,}元，由{'被告' if kind == 'first_award' else '原告'}负担。")
        lines.append("如不服本判决，可以在判决书送达之日起十五日内向本院递交上诉状，上诉于"
                     f"{court2}。")

    lines += ["", "审 判 长  " + person(rng), "审 判 员  " + person(rng), "", cn_date(judged, zero="○" if rng.random() < 0.35 else "〇"),
              "书 记 员  " + person(rng)]

    return {
        "id": f"doc-{idx:03d}",
        "slice": {"kind": kind, "amount_style": amount_style, "ocr_noise": noisy},
        "text": "\n".join(lines),
        "gold": {
            "case_number": case_no,
            "court": court,
            "plaintiff": plaintiff,
            "defendant": defendant,
            "amount": f"{gold_amount}.00" if gold_amount is not None else None,
            "judgment_date": judged.isoformat(),
        },
    }


def generate(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    return [make_doc(rng, i + 1) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=Path("data/judgments.jsonl"))
    args = ap.parse_args()

    docs = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {len(docs)} documents to {args.out}")


if __name__ == "__main__":
    main()
