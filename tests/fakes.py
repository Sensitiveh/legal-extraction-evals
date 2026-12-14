"""Scripted stand-ins for a model, so the agent loop can be tested offline.

HeuristicAgentClient plays the part of a sensible model: it follows the strategy
in prompts/agent.md (header, then 判决如下, then the signature block) and answers
from what the tools returned. It is not meant to be good at extraction; it is
meant to exercise every path through the loop with realistic tool traffic.
"""

from __future__ import annotations

import json
import re

_LINE = re.compile(r"^(\d+): (.*)$")


def _call(i: int, name: str, args: dict) -> dict:
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def _reply(tool_calls=None, content=None) -> dict:
    return {"message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "latency_s": 0.01}


class ScriptedClient:
    """Returns the given replies in order, ignoring the conversation."""

    model = "scripted"

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, messages, tools=None, json_mode=False):
        self.calls += 1
        return self.replies.pop(0) if self.replies else _reply(content=None)


class HeuristicAgentClient:
    model = "heuristic"

    def complete(self, messages, tools=None, json_mode=False):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        n = len(tool_msgs)
        if n == 0:
            return _reply([_call(1, "read", {"start": 1, "end": 10})])
        if n == 1:
            return _reply([_call(2, "search", {"pattern": "判决如下"}), _call(3, "search", {"pattern": r"书\s*记\s*员"})])
        if n == 3:
            op = json.loads(tool_msgs[1]["content"])[0]["line"]
            clerk = json.loads(tool_msgs[2]["content"])[-1]["line"]
            return _reply([_call(4, "read", {"start": op, "end": op + 3}),
                           _call(5, "read", {"start": clerk - 1, "end": clerk - 1})])
        return _reply([_call(6, "submit", self._answer(tool_msgs))])

    @staticmethod
    def _lines(content: str) -> list[str]:
        return [m.group(2) for m in map(_LINE.match, content.split("\n")) if m]

    def _answer(self, tool_msgs) -> dict:
        header = self._lines(tool_msgs[0]["content"])
        operative = self._lines(tool_msgs[3]["content"])
        date_line = self._lines(tool_msgs[4]["content"])[0]

        def field(value, evidence):
            return {"value": value, "evidence": evidence}

        out = {"court": field(header[0], header[0]), "case_number": field(header[2], header[2])}
        for line in header:
            m = re.match(r"(?:原告|被上诉人（原审原告）|上诉人（原审原告）)：(.+?)。", line)
            if m:
                out["plaintiff"] = field(m.group(1), line)
            m = re.match(r"(?:被告|被上诉人（原审被告）|上诉人（原审被告）)：(.+?)。", line)
            if m:
                out["defendant"] = field(m.group(1), line)
        amount = None
        for line in operative[1:]:
            m = re.search(r"支付\S*?(?:货款|借款本金|租金|服务费)(\d[\d,.]*万?元)", line)
            if m:
                amount = field(m.group(1), m.group(1))
                break
        out["amount"] = amount or field(None, None)
        out["judgment_date"] = field(date_line, date_line)
        return out
