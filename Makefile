.PHONY: test data regex llm-v1 llm-v2 compare gate

test:
	python -m pytest -q

data:
	python -m evals.generate

regex:
	python -m evals.run --extractor regex --name regex

llm-v1:
	python -m evals.run --extractor llm --prompt v1 --name llm-v1

llm-v2:
	python -m evals.run --extractor llm --prompt v2 --name llm-v2

compare:
	python -m evals.compare runs/llm-v1 runs/llm-v2 --max-drop 1

gate:
	python -m evals.run --extractor regex --name ci
	python -m evals.compare baselines/regex.json runs/ci --max-drop 0
