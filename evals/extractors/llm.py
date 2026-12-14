"""LLM extractor for any OpenAI-compatible chat completions endpoint.

Configured with environment variables, so the same code runs against DeepSeek,
OpenAI, a local vLLM server, etc.:

    LLM_BASE_URL   e.g. https://api.deepseek.com/v1  (default: https://api.openai.com/v1)
    LLM_API_KEY
    LLM_MODEL      e.g. deepseek-chat, gpt-4o-mini

Responses are cached on disk keyed by (model, prompt version, document id, prompt
hash). Re-running an eval after changing the scoring code costs nothing, and a
changed prompt never reuses stale answers.

Only the standard library is used, so CI doesn't need extra packages.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..normalize import FIELDS

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
CACHE_DIR = Path(".cache/llm")


class LLMExtractor:
    def __init__(self, prompt_version: str = "v2", model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 use_cache: bool = True, timeout: int = 60):
        self.prompt_version = prompt_version
        self.prompt = (PROMPTS_DIR / f"{prompt_version}.md").read_text(encoding="utf-8")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.use_cache = use_cache
        self.timeout = timeout
        self.prompt_hash = hashlib.sha256(self.prompt.encode()).hexdigest()[:10]

    @property
    def name(self) -> str:
        return f"{self.model}@{self.prompt_version}"

    def _cache_path(self, doc_id: str) -> Path:
        safe_model = re.sub(r"[^\w.-]", "_", self.model)
        return CACHE_DIR / safe_model / f"{self.prompt_version}-{self.prompt_hash}" / f"{doc_id}.json"

    def _call(self, text: str) -> str:
        if not self.api_key:
            raise RuntimeError("LLM_API_KEY is not set")
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": text},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise RuntimeError("unreachable")

    def extract(self, text: str, doc_id: str) -> dict:
        path = self._cache_path(doc_id)
        if self.use_cache and path.exists():
            raw = path.read_text(encoding="utf-8")
        else:
            raw = self._call(text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(raw, encoding="utf-8")
        return parse_response(raw)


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
