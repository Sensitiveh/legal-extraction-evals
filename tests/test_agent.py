import json

import pytest

from evals.extractors import agent as agent_mod
from evals.extractors.agent import AgentExtractor, Document
from evals.generate import generate
from evals.metrics import aggregate, score_doc

from .fakes import HeuristicAgentClient, ScriptedClient, _call, _reply


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod, "CACHE_DIR", tmp_path / "cache")


def test_search_falls_back_to_literal_on_a_bad_regex():
    doc = Document("第一行\n判决如下：(\n第三行")
    assert doc.search("判决如下：(")[0]["line"] == 2


def test_read_is_capped_and_numbered():
    doc = Document("\n".join(f"line {i}" for i in range(1, 101)))
    out = doc.read(1, 100).split("\n")
    assert len(out) == agent_mod.MAX_READ_LINES
    assert out[0] == "1: line 1"


def test_loop_stops_at_submit_and_parses_the_answer():
    answer = {"amount": {"value": 5, "evidence": "5元"}}
    client = ScriptedClient([
        _reply([_call(1, "read", {"start": 1, "end": 2})]),
        _reply([_call(2, "submit", answer)]),
        _reply(content="should never be reached"),
    ])
    ex = AgentExtractor(client=client)
    out = ex.extract("a\nb\n5元", "d1")
    assert out["amount"] == {"value": 5, "evidence": "5元"}
    assert client.calls == 2
    assert out["_meta"]["steps"] == 2


def test_running_out_of_steps_returns_nulls_not_an_exception():
    looping = [_reply([_call(i, "read", {"start": 1, "end": 1})]) for i in range(20)]
    ex = AgentExtractor(client=ScriptedClient(looping), max_steps=3)
    out = ex.extract("only line", "d2")
    assert all(out[f]["value"] is None for f in ("amount", "court"))
    assert out["_meta"]["steps"] == 3


def test_plain_json_answer_without_submit_is_accepted():
    ex = AgentExtractor(client=ScriptedClient([_reply(content=json.dumps({"court": {"value": "x", "evidence": "x"}}))]))
    assert ex.extract("x", "d3")["court"]["value"] == "x"


def test_results_are_cached_per_document(tmp_path):
    client = ScriptedClient([_reply([_call(1, "submit", {})])])
    ex = AgentExtractor(client=client)
    ex.extract("x", "d4")
    ex.extract("x", "d4")
    assert client.calls == 1


def test_heuristic_agent_end_to_end_on_the_dataset():
    """The whole loop on every document, with realistic tool traffic.

    The heuristic is deliberately simple, so this checks plumbing, not quality:
    the agent never sees the appendix, so it must not be fooled by it, and every
    evidence quote it copies from a tool result must count as grounded.
    """
    docs = generate()
    ex = AgentExtractor(client=HeuristicAgentClient())
    preds = [ex.extract(d["text"], d["id"]) for d in docs]
    summary = aggregate(docs, [score_doc(d, p) for d, p in zip(docs, preds)])
    assert summary["by_length_accuracy"]["long"]["judgment_date"] == 1.0
    assert summary["fields"]["court"]["f1"] == 1.0
    assert summary["grounded_rate"] > 0.9


class RecordingClient(ScriptedClient):
    """Remembers what history it was sent on each turn."""

    def __init__(self, replies):
        super().__init__(replies)
        self.seen = []

    def complete(self, messages, tools=None, json_mode=False):
        self.seen.append([dict(m) for m in messages])
        return super().complete(messages, tools, json_mode)


def test_reasoning_content_is_sent_back_on_later_turns():
    first = _reply([_call(1, "read", {"start": 1, "end": 1})])
    first["message"]["reasoning_content"] = "先看表头。"
    client = RecordingClient([first, _reply([_call(2, "submit", {})])])
    AgentExtractor(client=client).extract("第一行", "d5")
    assistant_turns = [m for m in client.seen[1] if m["role"] == "assistant"]
    assert assistant_turns[0]["reasoning_content"] == "先看表头。"


def test_usage_sums_cache_hits_and_reasoning_across_turns():
    def turn(tool_calls):
        r = _reply(tool_calls)
        r["usage"] = {"prompt_tokens": 100, "completion_tokens": 30, "prompt_cache_hit_tokens": 80,
                      "completion_tokens_details": {"reasoning_tokens": 25}}
        return r

    client = ScriptedClient([turn([_call(1, "read", {"start": 1, "end": 1})]), turn([_call(2, "submit", {})])])
    meta = AgentExtractor(client=client).extract("x", "d6")["_meta"]
    assert meta["usage"]["prompt_tokens"] == 200
    assert meta["usage"]["prompt_cache_hit_tokens"] == 160
    assert meta["usage"]["completion_tokens_details"]["reasoning_tokens"] == 50
