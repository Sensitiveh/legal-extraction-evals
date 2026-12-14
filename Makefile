.PHONY: test data regex regex-verify llm-v1 llm-v2 llm-focused agent compare compare-context compare-agent gate

PYTHON ?= python3

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) -m evals.generate

regex:
	$(PYTHON) -m evals.run --extractor regex --name regex

regex-verify:
	$(PYTHON) -m evals.run --extractor regex --verify --name regex-verify

llm-v1:
	$(PYTHON) -m evals.run --extractor llm --prompt v1 --name llm-v1

llm-v2:
	$(PYTHON) -m evals.run --extractor llm --prompt v2 --name llm-v2

llm-focused:
	$(PYTHON) -m evals.run --extractor llm --prompt v2 --context focused --name llm-v2-focused

agent:
	$(PYTHON) -m evals.run --extractor agent --prompt v2 --name agent-v2

compare:
	$(PYTHON) -m evals.compare runs/llm-v1 runs/llm-v2 --max-drop 1

compare-context:
	$(PYTHON) -m evals.compare runs/llm-v2 runs/llm-v2-focused --max-drop 1

compare-agent:
	$(PYTHON) -m evals.compare runs/llm-v2 runs/agent-v2 --max-drop 1

gate:
	$(PYTHON) -m evals.run --extractor regex --name ci
	$(PYTHON) -m evals.compare baselines/regex.json runs/ci --max-drop 0
	$(PYTHON) -m evals.run --extractor regex --verify --name ci-verify
	$(PYTHON) -m evals.compare baselines/regex_verify.json runs/ci-verify --max-drop 0
