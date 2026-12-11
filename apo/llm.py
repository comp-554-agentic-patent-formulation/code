"""OpenAI-compatible chat client with a persistent cache and per-call token accounting.

The same code talks to Ollama (laptops), vLLM (NOTS GPUs) and OpenAI (optional GPT-4.1 runs):
all three serve POST {base_url}/chat/completions. Only the endpoint profile in config changes.

Every call records prompt and completion token counts so RQ4 can report the cost of each unit
of utility. The cache key covers endpoint model, messages, sampling options and seed, so reruns
are free and an interrupted experiment resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_calls: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_calls += other.cached_calls
        self.seconds += other.seconds

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cached_calls": self.cached_calls,
            "seconds": round(self.seconds, 2),
        }


@dataclass
class LLMResult:
    text: str
    usage: Usage = field(default_factory=Usage)


class Cache:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.path = path
        conn = self._conn()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, response TEXT, "
            "prompt_tokens INT, completion_tokens INT, seconds REAL)"
        )
        conn.commit()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self.path, timeout=60)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        return self._local.conn

    def get(self, key: str):
        return self._conn().execute(
            "SELECT response, prompt_tokens, completion_tokens, seconds FROM calls WHERE key=?",
            (key,),
        ).fetchone()

    def put(self, key, response, pt, ct, secs):
        conn = self._conn()
        conn.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?)", (key, response, pt, ct, secs))
        conn.commit()


@dataclass
class Endpoint:
    """One OpenAI-compatible model endpoint (a role such as generator or judge)."""

    base_url: str
    model: str
    api_key_env: str | None = None

    @property
    def api_key(self) -> str:
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {self.api_key_env} is not set")
            return key
        return "not-needed"  # Ollama and a local vLLM server accept any key


class LLMClient:
    def __init__(self, cache_path: str, timeout_s: int = 600):
        self.cache = Cache(cache_path)
        self.http = httpx.Client(timeout=timeout_s)

    def chat(
        self,
        endpoint: Endpoint,
        messages: list[dict],
        temperature: float = 0.0,
        seed: int = 0,
        max_tokens: int = 700,
        json_mode: bool = False,
    ) -> LLMResult:
        payload = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        # The cache is keyed on the model name, not the URL, so a laptop cache and a cluster cache
        # can be merged; models with the same name are assumed to be the same weights.
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            # Cached calls keep their original token counts: cost belongs to the method, not to
            # whether this particular run happened to be resumed.
            text, pt, ct, secs = hit
            return LLMResult(text, Usage(1, pt, ct, 1, secs))
        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {endpoint.api_key}"}
        last_err = None
        for attempt in range(5):
            try:
                t0 = time.time()
                resp = self.http.post(url, json=payload, headers=headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(f"status {resp.status_code}", request=resp.request, response=resp)
                resp.raise_for_status()
                data = resp.json()
                secs = time.time() - t0
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
                self.cache.put(key, text, pt, ct, secs)
                return LLMResult(text, Usage(1, pt, ct, 0, secs))
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as err:
                last_err = err
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call to {endpoint.model} failed after retries: {last_err}")


def parse_json(text: str) -> dict | list | None:
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = text.find(open_c), text.rfind(close_c)
        if i >= 0 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


def clean_claim(text: str) -> str:
    """Strip chatter a model adds around a claim and normalise whitespace."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^(?:\*\*)?(?:revised|improved|new|final|edited|updated)?\s*claim\s*1?\s*[:.\-]?(?:\*\*)?\s*",
                  "", text, flags=re.I)
    # Cut trailing commentary that starts a new paragraph ("Changes made: ...").
    parts = re.split(r"\n\s*\n(?=\W*(?:note|explanation|changes|this revis|the revis|i have|here|rationale|summary of)\b)",
                     text, flags=re.I)
    text = parts[0]
    text = re.sub(r"^\s*1\s*[.)]\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("**", "")
    if text and not text.endswith("."):
        text += "."
    return text
