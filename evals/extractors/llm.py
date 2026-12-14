"""LLM extractor for any OpenAI-compatible chat completions endpoint.

Configured with environment variables, so the same code runs against DeepSeek,
OpenAI, a local vLLM server, etc.:

    LLM_BASE_URL          e.g. https://api.deepseek.com  (default: https://api.openai.com/v1)
    LLM_API_KEY
    LLM_MODEL             e.g. deepseek-v4-pro, deepseek-flash, gpt-4.1-mini
    LLM_REASONING_EFFORT  optional: low / high / max, for models that think before answering
    LLM_THINKING          optional: enabled / disabled (DeepSeek's switch for thinking mode)
    LLM_TIMEOUT           seconds per request before giving up on it (default 240)
    LLM_RETRIES           how many times a timed-out or dropped request is retried (default 2)

Reasoning models return their reasoning in `reasoning_content`. In a tool-calling
conversation DeepSeek requires it to be sent back on every later turn (it
answers 400 otherwise), so the agent keeps it in the history.

Responses are cached on disk keyed by (model, prompt version, prompt hash,
context strategy, document id). Re-running an eval after changing the scoring
code costs nothing, and a changed prompt never reuses stale answers. Token usage
and latency are cached with the answer, so cost numbers survive re-scoring too.

Context strategies:
    full     the whole judgment
    focused  header + operative part + signature only (see evals/sections.py)

Only the standard library is used, so CI doesn't need extra packages.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..normalize import FIELDS
from ..sections import focused_context

CONTEXTS = ("full", "focused")

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
CACHE_DIR = Path(".cache/llm")


# Failures where the same request usually succeeds a moment later: a stalled
# read, or a connection the server or a proxy dropped mid-response.
TRANSIENT = (TimeoutError, socket.timeout, ConnectionError, http.client.RemoteDisconnected,
             http.client.IncompleteRead, ssl.SSLEOFError, ssl.SSLZeroReturnError)


class ChatClient:
    """Minimal client for /chat/completions. Shared by the one-shot extractor and
    the agent, and easy to replace with a scripted fake in tests."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, timeout: int | None = None):
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-v4-pro")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.timeout = timeout or int(os.environ.get("LLM_TIMEOUT", "240"))
        # Timeouts on long reasoning runs were mostly a stalled connection, not a
        # model still thinking: the same request usually came back in ~30 s on a
        # retry. So a moderate timeout plus retries beats one very long wait.
        self.timeout_retries = int(os.environ.get("LLM_RETRIES", "2"))
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT") or None
        self.thinking = os.environ.get("LLM_THINKING") or None
        self._json_mode_ok = True

    @property
    def settings(self) -> str:
        """Part of the cache key: the same model with different effort is a different run."""
        return f"effort={self.reasoning_effort or 'default'},thinking={self.thinking or 'default'}"

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 json_mode: bool = False) -> dict:
        """Returns {"message": <assistant message>, "usage": {...}, "latency_s": float}."""
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is not set")
        body: dict = {"model": self.model, "temperature": 0, "messages": messages}
        if json_mode and self._json_mode_ok:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.thinking:
            body["thinking"] = {"type": self.thinking}

        timeouts = 0
        server_errors = 0
        while True:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body, ensure_ascii=False).encode(),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                t0 = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                return {
                    "message": data["choices"][0]["message"],
                    "usage": data.get("usage") or {},
                    "latency_s": round(time.monotonic() - t0, 3),
                }
            except urllib.error.HTTPError as e:
                if e.code == 400 and "response_format" in body:
                    # Some models reject JSON mode (e.g. while thinking). The prompt
                    # already asks for JSON and parse_response copes with prose around
                    # it, so drop the flag for the rest of the run and retry.
                    self._json_mode_ok = False
                    body.pop("response_format")
                    continue
                if e.code in (429, 500, 502, 503) and server_errors < 3:
                    server_errors += 1
                    time.sleep(2 ** server_errors)
                    continue
                raise
            except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError,
                    http.client.HTTPException, ssl.SSLError) as e:
                reason = getattr(e, "reason", e)
                if not isinstance(reason, TRANSIENT):
                    raise
                timeouts += 1
                if timeouts > self.timeout_retries:
                    if isinstance(reason, (TimeoutError, socket.timeout)):
                        raise TimeoutError(f"timed out {timeouts} times, {self.timeout}s each") from e
                    raise
                time.sleep(2)


class LLMExtractor:
    def __init__(self, prompt_version: str = "v2", model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 use_cache: bool = True, timeout: int = 60, context: str = "full",
                 client: ChatClient | None = None):
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}")
        self.context = context
        self.prompt_version = prompt_version
        self.prompt = (PROMPTS_DIR / f"{prompt_version}.md").read_text(encoding="utf-8")
        self.client = client or ChatClient(model=model, base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = self.client.model
        self.use_cache = use_cache
        settings = getattr(self.client, "settings", "")
        self.prompt_hash = hashlib.sha256((self.prompt + settings).encode()).hexdigest()[:10]

    @property
    def name(self) -> str:
        suffix = "" if self.context == "full" else f"+{self.context}"
        return f"{self.model}@{self.prompt_version}{suffix}"

    def _cache_path(self, doc_id: str) -> Path:
        safe_model = re.sub(r"[^\w.-]", "_", self.model)
        return (CACHE_DIR / safe_model / f"{self.prompt_version}-{self.prompt_hash}" / self.context
                / f"{doc_id}.json")

    def _call(self, text: str) -> dict:
        r = self.client.complete(
            [{"role": "system", "content": self.prompt}, {"role": "user", "content": text}],
            json_mode=True,
        )
        return {"content": r["message"].get("content") or "", "usage": r["usage"], "latency_s": r["latency_s"]}

    def extract(self, text: str, doc_id: str) -> dict:
        """Returns {field: {value, evidence}} plus a "_meta" entry with usage."""
        path = self._cache_path(doc_id)
        if self.use_cache and path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            context = focused_context(text) if self.context == "focused" else text
            record = self._call(context)
            record["input_chars"] = len(context)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        out = parse_response(record["content"])
        out["_meta"] = {k: record.get(k) for k in ("usage", "latency_s", "input_chars")}
        return out


def parse_response(raw: str) -> dict:
    """Turn the model's JSON into {field: {value, evidence}}.

    Anything malformed becomes a null prediction for that field. A broken response
    should lose points, not crash the run.
    """
    out = {f: {"value": None, "evidence": None} for f in FIELDS}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return out
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return out

    for f in FIELDS:
        item = data.get(f)
        if isinstance(item, dict):
            out[f] = {"value": item.get("value"), "evidence": item.get("evidence")}
        elif item is not None:
            out[f] = {"value": item, "evidence": None}
    return out
