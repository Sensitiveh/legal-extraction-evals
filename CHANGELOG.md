# Changelog

## 0.3.0

- Model results for deepseek-v4-pro at max reasoning effort: v1 vs v2 prompt, full vs focused context, one-shot vs agent, with paired tests and cost estimates.
- DeepSeek V4 support: reasoning effort and thinking mode, reasoning_content kept in tool-calling history, JSON-mode fallback.
- Configurable timeout (the client used to ignore LLM_TIMEOUT and stop at 60 s); retries on stalled or dropped connections.
- Cache-hit and reasoning tokens reported per run and in compare, including for the agent.
- Readable error messages for common setup mistakes; a failed document no longer aborts the run.
- CI on Python 3.9 and 3.12.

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
