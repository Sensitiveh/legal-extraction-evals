# legal-extraction-evals

**English** · [中文](README.zh-CN.md)

An evaluation harness for pulling structured fields out of Chinese civil court judgments (民事判决书): case number, court, plaintiff, defendant, the amount awarded, and the judgment date.

I built this because of a problem I kept running into on a legal knowledge platform I work on. We extract key facts from case files so lawyers don't have to retype them, and every time I changed a prompt or swapped a model provider, the only way to know whether things got better was to eyeball a handful of documents. That doesn't scale, and it hides the failures that matter. A lawyer doesn't care that 9 out of 10 dates are right. They care that the tenth one went into a filing.

So this repo has:

- a fixed, versioned dataset with the traps that actually break extraction
- a scorer that is strict about what counts as correct, and a check for whether each answer is backed by the text
- confidence intervals and a paired comparison, so a "better" prompt has to beat noise
- three ways of extracting: a regex baseline, a one-shot model call (full or focused context), and a tool-using agent that never sees the whole document
- a verifier that turns confident wrong answers into blanks
- a CI gate that fails a pull request if any single field gets worse

The dataset is synthetic. Every name, company, case number and amount is made up, so nothing here comes from a real client. The documents follow the structure of real judgments.

## The data

80 judgments, generated deterministically from a seed (`python -m evals.generate`):

| kind | count | what makes it hard |
|---|---|---|
| first-instance, claim allowed | 42 | the claimed amount appears before the awarded amount; court fees come after it |
| appeal that changes the award | 22 | parties are labelled 上诉人/被上诉人; the "plaintiff" is whoever was 原审原告, sometimes the appellant and sometimes not. The first-instance case number and award are quoted in the body |
| first-instance, claims dismissed | 16 | there is no awarded amount. The right answer is `null`, and anything else is a wrong answer |

Across all of them:

- filing and hearing dates are in Arabic numerals in the body; the judgment date is at the end in Chinese numerals (二〇二六年三月十四日)
- 31 documents use ○ instead of 〇 in the year, as real scans often do
- 21 documents have OCR-style spaces inside the case number (`（2026）陕0113民初3163 号`)
- awarded amounts are written four ways: `1,280,000元`, `1280000.00元`, `128万元`, and with the 大写 form in brackets

The last 20 documents are **long** (about 3,800 characters against 530 for the rest). They add an evidence list of 30–60 dated payments, and after the signature an appendix that quotes statutes and another court's judgment, with its own case number, parties, amount and date. In these the last date and the last amount in the file are both wrong answers. The first 60 documents are identical to v0.1, so earlier results stay comparable.

## Scoring

Every prediction is normalised before comparison, so `128万元`, `1,280,000元` and `壹佰贰拾捌万元整` are the same amount. Normalisation is deliberately narrow. If a value can't be parsed, it's scored as wrong, not skipped.

Per field:

- **precision**: when the extractor gives a value, how often it's right. This is the number I care about most, because a wrong value is worse than a blank one.
- **recall**: how many of the real values it finds
- **accuracy**: share of documents where the field is right, including correctly returning `null`

Per run:

- **all six right**: share of documents a lawyer could accept without touching anything
- **grounded rate**: each prediction comes with an evidence quote. It counts as grounded only if the quote appears verbatim in the document *and* contains the value. The right amount with an invented source sentence still fails.
- **accuracy by document kind and by length**, so a regression on appeals or long files doesn't get averaged away
- **95% bootstrap intervals** on the headline numbers
- **cost**: characters sent, prompt/completion tokens, p50/p95 latency, and tool steps for the agent

### Is the difference real?

With 80 documents, one document flipping moves "all six right" by 1.25 points. `evals.compare` given two run directories does a **paired bootstrap**: resample documents, score both runs on the same resample, and look at the difference. It reports the 95% interval of the difference and how often the candidate is *not* better. Because both runs face the same hard documents, most of the variance cancels, and real differences show up with far fewer samples than an unpaired test would need.

## Results without a model

These run in CI on every push; no API key needed.

**Regex baseline** (`make regex`). This is what you'd write in an afternoon. It isn't a straw man: it looks for the amount after 判决如下 and handles Chinese-numeral dates.

| field | precision | recall | F1 | accuracy |
|---|---|---|---|---|
| case_number | 0.894 | 0.738 | 0.808 | 0.738 |
| court | 1.000 | 1.000 | 1.000 | 1.000 |
| plaintiff | 0.892 | 0.725 | 0.800 | 0.725 |
| defendant | 0.892 | 0.725 | 0.800 | 0.725 |
| amount | 0.800 | 1.000 | 0.889 | 0.800 |
| judgment_date | 0.425 | 0.425 | 0.425 | 0.425 |

Macro F1 0.787 [0.750, 0.821]. All six right on 17.5% of documents [10.0%, 26.2%].

The error log (`runs/regex/errors.md`) shows why the averages shouldn't be trusted:

- **amount** is wrong on every dismissed case. There's no award, so the first number after 判决如下 is the court fee. Recall 1.0, precision 0.80, which is exactly the wrong way round for a review tool.
- **judgment_date** fails whenever the year is written with ○ (the regex only knows 〇, so it falls back to the hearing date), and on every long document, where the last date belongs to the cited case in the appendix.
- **case_number** picks up the *first-instance* number quoted in the body when an OCR-damaged header doesn't match. Wrong case, right format.
- **plaintiff/defendant** are missed in appeals, and in long appeals the regex grabs the parties of the judgment quoted in the appendix.

The dangerous failures aren't the blanks. They're the well-formed wrong answers.

**Regex + verifier** (`make regex-verify`). `evals/verify.py` runs after any extractor, makes no model calls, and only ever *removes* values. Each check is something a lawyer knows about where a field lives:

| check | dropped on the regex run |
|---|---|
| judgment date not in the signature block | 46 |
| amount not on a line that orders a payment (it's the fee line) | 16 |
| party not in the header's party block | 14 |
| case number not in the header | 7 |

| field | precision | recall | F1 |
|---|---|---|---|
| case_number | 1.000 | 0.738 | 0.849 |
| court | 1.000 | 1.000 | 1.000 |
| plaintiff | 1.000 | 0.725 | 0.841 |
| defendant | 1.000 | 0.725 | 0.841 |
| amount | 1.000 | 1.000 | 1.000 |
| judgment_date | 1.000 | 0.425 | 0.597 |

Every field reaches precision 1.000. Macro F1 goes from 0.787 to 0.854 (paired Δ +0.067, 95% CI [+0.054, +0.080], p < 0.001). On dismissed cases the amount is now correctly `null`. "All six right" moves from 17.5% to 20.0%, but the paired test gives p = 0.13 for that, so I don't claim it as an improvement. Nothing in the verifier is specific to regex; it's meant to sit behind a model.

There's a test that the verifier never removes a correct, well-quoted answer, and another that regex + verifier makes no confident mistakes on any of the 80 documents.

## Running a model

Any OpenAI-compatible endpoint works. Configuration is through environment variables, and there are no dependencies beyond the standard library:

```bash
export LLM_API_KEY=...
export LLM_BASE_URL=https://api.deepseek.com   # or https://api.openai.com/v1, a local vLLM, ...
export LLM_MODEL=deepseek-v4-pro

make llm-v1 llm-v2 && make compare               # does the detailed prompt help, and on which fields?
make llm-focused && make compare-context         # same accuracy with a fraction of the tokens?
make agent && make compare-agent                 # tool use vs. one shot
```

Add `--verify` to any `python -m evals.run` command to put the verifier behind the model.

For models that reason before answering, `LLM_REASONING_EFFORT` (low / high / max) and, on DeepSeek, `LLM_THINKING` (enabled / disabled) are passed through. Both are part of the cache key, so "same model, more thinking" is its own run and can be compared like any other. In tool-calling runs the model's `reasoning_content` is kept in the history, which DeepSeek requires.

### Three ways of giving the model the document

**Full context.** The whole judgment in one prompt. Simple, and the distractors are all in there.

**Focused context** (`--context focused`). `evals/sections.py` cuts the judgment into header, operative part and signature block and sends only those. On the long documents that's 8% of the text and none of the appendix. The split falls back to the full text if it can't find the skeleton, so an odd layout costs tokens, not accuracy. The question for the eval: does accuracy hold while the token count drops?

**Agent** (`--extractor agent`). The model never sees the judgment. It gets three tools: `search(pattern)`, `read(start, end)` (at most 40 lines) and `submit(fields)`. It has to go and find each field the way a person skims a long judgment: header first, then 判决如下, then the lines above 书记员. The loop is bounded by `--max-steps`. Running out of steps yields nulls, not a crash. The documents here fit in a context window easily, so this isn't about necessity. A real case file is dozens of documents, and this is the smallest setting where the two approaches can be compared on the same scorer, tokens included.

The prompts are in `prompts/`: `v1.md` just names the fields; `v2.md` defines each one the way a lawyer would ("the principal this judgment orders paid, not the claim, not the first-instance award, not fees"), says a blank beats a guess, and asks for evidence copied character for character; `agent.md` adds the tool strategy.

Responses, token usage and latency are cached in `.cache/llm/`, keyed by model, prompt version, a hash of the prompt text and the context strategy. Re-scoring is free, and editing a prompt never reuses old answers.

## CI

`.github/workflows/evals.yml` runs on every push and pull request:

1. unit tests (140): normalisers, scoring, grounding, bootstrap, section splitting, the agent loop against a scripted model, the verifier, and a check that the committed dataset still matches the generator
2. regex and regex + verifier against their committed baselines, with zero tolerance

With an `LLM_API_KEY` secret and a committed `baselines/model.json`, pull requests also run the model eval and fail if any field's F1, the all-six-right rate or the grounded rate drops by more than 0.02.

## Layout

```
data/judgments.jsonl           the dataset (generated, committed)
evals/generate.py              dataset generator
evals/normalize.py             per-field normalisation
evals/metrics.py               scoring and grounding
evals/stats.py                 bootstrap intervals, paired comparison
evals/sections.py              header / operative / signature split
evals/verify.py                structural checks that drop suspect values
evals/run.py                   run an extractor; writes predictions, summary, error log
evals/compare.py               diff two runs, paired test, exit 1 on regression
evals/extractors/regex_baseline.py
evals/extractors/llm.py        OpenAI-compatible client, one-shot extractor, caching
evals/extractors/agent.py      search / read / submit tool loop
prompts/                       v1, v2, agent
baselines/                     committed summaries the CI gate compares against
tests/fakes.py                 scripted model for offline agent tests
```

## Limitations

- 80 synthetic documents are enough to catch regressions and compare approaches. They are not a benchmark. The templates are mine, and a model can do well here and still fail on a real judgment with an unusual structure.
- Exact match after normalisation is strict on names. A company's short name is scored wrong. For this use case I think that's right, since the name goes into a document, but it's a choice.
- Grounding checks that the quote exists and contains the value, and the verifier checks *where* it is. Neither checks that the value is *legally* the right one. A payment order to the wrong party would pass both.
- The verifier's checks are tied to the structure of 民事判决书. Other document types (rulings, mediation agreements) need their own rules.

## Next

- a slice of real, public judgments from 中国裁判文书网 with hand-checked labels, to see how far the synthetic numbers transfer
- multi-document matters for the agent: find the operative judgment among filings, evidence and earlier rulings
- per-field confidence, so a review UI can sort by "most likely wrong"

## Licence

MIT
