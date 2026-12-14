# legal-extraction-evals

An evaluation harness for pulling structured fields out of Chinese civil court judgments (民事判决书): case number, court, plaintiff, defendant, the amount awarded, and the judgment date.

I built this because of a problem I kept running into on a legal knowledge platform I work on. We extract key facts from case files so lawyers don't have to retype them, and every time I changed a prompt or swapped a model provider, the only way to know whether things got better was to eyeball a handful of documents. That doesn't scale, and it hides the failures that matter. A lawyer doesn't care that 9 out of 10 dates are right. They care that the tenth one went into a filing.

So this repo has a fixed, versioned dataset, a scorer that is strict about what counts as correct, a check for whether each answer is actually backed by the text, and a CI gate that fails a pull request if any single field gets worse.

The dataset is synthetic. Every name, company, case number and amount is made up, so nothing here comes from a real client. The documents follow the structure of real judgments, and I built in the specific traps that tripped up extraction in practice.

## What's in the data

60 judgments, generated deterministically from a seed (`python -m evals.generate`):

| kind | count | what makes it hard |
|---|---|---|
| first-instance, claim allowed | 31 | the claimed amount appears before the awarded amount; court fees come after it |
| appeal that changes the award | 15 | parties are labelled 上诉人/被上诉人; the "plaintiff" is whoever was 原审原告, which is sometimes the appellant and sometimes not. The first-instance case number and award are quoted in the body |
| first-instance, claims dismissed | 14 | there is no awarded amount. The right answer is `null`, and anything else is a wrong answer |

Across all of them:

- the filing and hearing dates are in Arabic numerals in the body, and the judgment date is at the end in Chinese numerals (二〇二六年三月十四日)
- 26 documents use ○ instead of 〇 in the year, which is common in real scans
- 17 documents have OCR-style spaces inside the case number (`（2026）陕0113民初3163 号`)
- awarded amounts are written four ways: `1,280,000元`, `1280000.00元`, `128万元`, and with the 大写 form in brackets

## How scoring works

Every prediction is normalised before comparison, so `128万元`, `1,280,000元` and `壹佰贰拾捌万元整` are the same amount, and `（2026）陕0113民初 4567 号` matches `(2026)陕0113民初4567号`. Normalisation is deliberately narrow. If a value can't be parsed, it's scored as wrong, not skipped.

Per field:

- **precision**: when the extractor gives a value, how often is it right. This is the number I care about most, because a wrong value is worse than a blank one.
- **recall**: how many of the real values it finds
- **accuracy**: share of documents where the field is right, including correctly returning `null`

Plus three document-level numbers:

- **all six right**: the share of documents a lawyer could accept without touching anything
- **grounded rate**: each prediction comes with an evidence quote. A prediction is grounded only if that quote appears verbatim in the document *and* contains the value. If the model returns the right amount but invents the sentence it came from, it still fails this check. That's the closest thing to a hallucination rate I can measure without a human in the loop.
- **accuracy by document kind**: so a regression on appeals doesn't get averaged away by the easy first-instance cases

## Baseline: regex

The regex extractor (`evals/extractors/regex_baseline.py`) is what you'd write in an afternoon. It isn't a straw man: it looks for the amount after 判决如下 rather than taking the first number, and it handles Chinese-numeral dates. It's the floor any model has to clear.

```
python -m evals.run --extractor regex --name regex
```

| field | precision | recall | F1 | accuracy |
|---|---|---|---|---|
| case_number | 0.935 | 0.717 | 0.811 | 0.717 |
| court | 1.000 | 1.000 | 1.000 | 1.000 |
| plaintiff | 1.000 | 0.750 | 0.857 | 0.750 |
| defendant | 1.000 | 0.750 | 0.857 | 0.750 |
| amount | 0.767 | 1.000 | 0.868 | 0.767 |
| judgment_date | 0.567 | 0.567 | 0.567 | 0.567 |

Macro F1 0.827. All six fields right on 23.3% of documents. Grounded 100%, which is expected for regex: it can only return text that exists.

The aggregate numbers look decent. The error log (`runs/regex/errors.md`) shows why they shouldn't be trusted:

- **amount** is wrong on all 14 dismissed cases. There's no award, so the first number after 判决如下 is the court fee. Every one of those is a confident wrong answer. Recall is 1.0 and precision is 0.77, which is exactly the wrong way round for a review tool.
- **judgment_date** fails on every document that writes the year with ○. The regex only knows 〇, so it falls back to the last Arabic date, which is the hearing date. It is wrong in a way that looks completely plausible.
- **case_number** has 3 confident errors. In noisy appeals the header doesn't match, so it picks up the *first-instance* case number quoted in the body. Wrong case, right format.
- **plaintiff/defendant** are never found in appeals, because the labels are different. These are at least honest misses.

That's the pattern I wanted the harness to catch: the dangerous failures aren't the blanks, they're the well-formed wrong answers.

## Running a model

Any OpenAI-compatible endpoint works. Configuration is through environment variables, and there are no dependencies beyond the standard library:

```bash
export LLM_API_KEY=...
export LLM_BASE_URL=https://api.deepseek.com/v1   # or https://api.openai.com/v1, a local vLLM, ...
export LLM_MODEL=deepseek-chat

make llm-v1      # minimal prompt
make llm-v2      # prompt with field definitions and disambiguation rules
make compare     # side-by-side table of v1 vs v2
```

Responses are cached in `.cache/llm/`, keyed by model, prompt version and a hash of the prompt text. Re-scoring after a metrics change is free, and editing a prompt never silently reuses old answers.

The two prompts are there to make the point of the harness concrete. `prompts/v1.md` just names the fields. `prompts/v2.md` defines each one the way a lawyer would ("the principal this judgment orders paid, not the claim, not the first-instance award, not fees"; "原审原告, which may be the 上诉人 or the 被上诉人"). It also tells the model that a blank is better than a guess, and asks for evidence copied character for character. Whether v2 is actually better, and on which fields, is what `make compare` is for.

## CI

`.github/workflows/evals.yml` runs on every push and PR:

1. unit tests: normalisers, scoring, grounding, and a check that the committed dataset still matches the generator
2. the regex baseline, compared against `baselines/regex.json` with zero tolerance

If you add `LLM_API_KEY` as a repository secret and commit a model baseline to `baselines/model.json`, PRs also run the model eval and fail if any field's F1, the all-six-right rate or the grounded rate drops by more than 0.02. That's the check I actually want before merging a prompt change.

## Layout

```
data/judgments.jsonl           the dataset (generated, committed)
evals/generate.py              dataset generator
evals/normalize.py             per-field normalisation
evals/metrics.py               scoring and grounding
evals/run.py                   run an extractor, write predictions / summary / error log
evals/compare.py               diff two runs, exit 1 on regression
evals/extractors/regex_baseline.py
evals/extractors/llm.py        OpenAI-compatible client with caching
prompts/v1.md, prompts/v2.md
baselines/regex.json           committed baseline the CI gate compares against
```

## Limitations

- 60 synthetic documents is enough to catch regressions and compare prompts, but it is not a benchmark. The templates are mine, and a model can do well here and still fail on a real 判决书 with an unusual structure.
- Exact match after normalisation is strict on names. A model that returns a company's short name is scored wrong. For this use case I think that's correct, since the name goes into a document, but it's a choice.
- Grounding checks that the quote exists and contains the value. It doesn't check that the quote is the *right* place in the document. A value copied from the claim line would be "grounded" and still wrong, which is why grounding is reported next to accuracy, not instead of it.

## Next

- a slice of real, public judgments from 中国裁判文书网 with hand-checked labels, to see how far the synthetic numbers transfer
- per-field confidence, so a review UI can sort by "most likely wrong" instead of showing everything
- a cost/latency column next to quality in the comparison table

## Licence

MIT
