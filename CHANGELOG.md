# Changelog

## 0.2.0

- 20 long judgments with evidence lists and an appendix of distractors after the signature. The first 60 documents are unchanged.
- Bootstrap intervals on every run; paired bootstrap when comparing two runs.
- `--context focused`: send only header, operative part and signature block.
- Token usage, latency and characters sent are recorded and cached with each response.
- Tool-using agent extractor (`search`, `read`, `submit`), bounded by `--max-steps`.
- Verifier (`--verify`): structural checks that drop suspect values without calling a model.
- CI gates regex and regex + verifier.
- Chinese README.

## 0.1.0

- 60 synthetic judgments, regex baseline, one-shot LLM extractor, scoring with grounding, compare gate, CI.
