"""Tool-using extractor.

The one-shot extractor sends the whole judgment (or a pre-cut part of it) and
hopes the model ignores the distractors. This one never sends the document. The
model gets three tools -- search, read, submit -- and has to go and find each
field, the way a person skims a long judgment: header first, then 判决如下, then
the signature block.

Why bother, when the documents here fit in context easily? Because real matters
don't: a case file is dozens of documents and thousands of pages. An extractor
that only works when everything fits in one prompt doesn't scale to that, and
this is the smallest setting where the two approaches can be compared on the
same scorer, including what each costs in tokens.

The loop is bounded (max_steps). If the model runs out of steps or never calls
submit, every field comes back null, which the scorer treats as a miss, not a
crash.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..normalize import FIELDS
from .llm import CACHE_DIR, PROMPTS_DIR, ChatClient, parse_response

MAX_READ_LINES = 40
MAX_SEARCH_RESULTS = 10

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Regular-expression search over the judgment's lines. Returns line numbers and text.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": f"Return lines start..end inclusive (1-based, at most {MAX_READ_LINES} lines).",
            "parameters": {
                "type": "object",
                "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the final answer. Call exactly once.",
            "parameters": {
                "type": "object",
                "properties": {f: {"type": "object"} for f in FIELDS},
                "required": list(FIELDS),
            },
        },
    },
]


class Document:
    """The tools' view of one judgment."""

    def __init__(self, text: str):
        self.lines = text.split("\n")

    def search(self, pattern: str) -> list[dict]:
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits = []
        for i, line in enumerate(self.lines, 1):
            if rx.search(line):
                hits.append({"line": i, "text": line[:200]})
                if len(hits) >= MAX_SEARCH_RESULTS:
                    break
        return hits

    def read(self, start: int, end: int) -> str:
        start = max(1, int(start))
        end = min(len(self.lines), int(end), start + MAX_READ_LINES - 1)
        if start > end:
            return f"(no lines; the document has {len(self.lines)} lines)"
        return "\n".join(f"{i}: {self.lines[i - 1]}" for i in range(start, end + 1))


def _run_tool(doc: Document, name: str, args: dict) -> str:
    if name == "search":
        return json.dumps(doc.search(str(args.get("pattern", ""))), ensure_ascii=False)
    if name == "read":
        return doc.read(args.get("start", 1), args.get("end", 1))
    return f"unknown tool {name!r}"


class AgentExtractor:
    def __init__(self, prompt_version: str = "v2", model: str | None = None,
                 use_cache: bool = True, max_steps: int = 10, client: ChatClient | None = None):
        base = (PROMPTS_DIR / f"{prompt_version}.md").read_text(encoding="utf-8")
        tools_prompt = (PROMPTS_DIR / "agent.md").read_text(encoding="utf-8")
        self.prompt = base + "\n\n" + tools_prompt
        self.prompt_version = prompt_version
        self.client = client or ChatClient(model=model)
        self.model = self.client.model
        self.max_steps = max_steps
        self.use_cache = use_cache
        settings = getattr(self.client, "settings", "")
        self.prompt_hash = hashlib.sha256((self.prompt + str(max_steps) + settings).encode()).hexdigest()[:10]

    @property
    def name(self) -> str:
        return f"{self.model}@{self.prompt_version}+agent"

    def _cache_path(self, doc_id: str) -> Path:
        safe_model = re.sub(r"[^\w.-]", "_", self.model)
        return CACHE_DIR / safe_model / f"agent-{self.prompt_version}-{self.prompt_hash}" / f"{doc_id}.json"

    def run(self, text: str) -> dict:
        """Run the loop. Returns {"answer", "steps", "transcript", "usage", "latency_s", "input_chars"}."""
        doc = Document(text)
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": f"The judgment has {len(doc.lines)} lines. Extract the six fields."},
        ]
        usage: dict = {"prompt_tokens": 0, "completion_tokens": 0}
        reasoning = 0
        latency = 0.0
        tool_chars = 0
        answer = None

        for step in range(1, self.max_steps + 1):
            r = self.client.complete(messages, tools=TOOLS)
            u = r.get("usage") or {}
            # Sum every numeric field the API reports (cache hits, cache misses, ...),
            # not just the two everyone has; reasoning tokens sit one level down.
            for k, v in u.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    usage[k] = usage.get(k, 0) + v
            reasoning += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            latency += r.get("latency_s") or 0.0
            msg = r["message"]
            # reasoning_content must go back to the API on later turns when tools are
            # in use (DeepSeek returns 400 without it), so keep it in the history.
            kept = ("role", "content", "tool_calls", "reasoning_content")
            messages.append({**{k: v for k, v in msg.items() if k in kept and v is not None}, "role": "assistant"})

            calls = msg.get("tool_calls") or []
            if not calls:
                # Some models answer in plain JSON instead of calling submit.
                if msg.get("content"):
                    answer = msg["content"]
                break

            for call in calls:
                fn = call.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if fn.get("name") == "submit":
                    answer = json.dumps(args, ensure_ascii=False)
                    result = "submitted"
                else:
                    result = _run_tool(doc, fn.get("name", ""), args)
                    tool_chars += len(result)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
            if answer is not None:
                break

        if reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        return {
            "answer": answer,
            "steps": step,
            "transcript": messages[1:],
            "usage": usage,
            "latency_s": round(latency, 3),
            "input_chars": tool_chars,
        }

    def extract(self, text: str, doc_id: str) -> dict:
        path = self._cache_path(doc_id)
        if self.use_cache and path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            record = self.run(text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        out = parse_response(record["answer"] or "{}")
        out["_meta"] = {k: record.get(k) for k in ("usage", "latency_s", "input_chars", "steps")}
        return out
