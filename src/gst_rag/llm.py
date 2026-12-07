"""Gemini calls for embeddings and text, with caching, retries and a simple rate limiter.

Free-tier quotas are per minute, so calls are spaced out and 429/5xx responses are retried with backoff. Every call is
cached on disk (see cache.py), so a finished evaluation can be re-run without calling the API again.
"""

from __future__ import annotations

import os
import re
import threading
import time

import numpy as np

from .cache import Cache

EMBED_MODEL = os.environ.get("GST_RAG_EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.environ.get("GST_RAG_MODEL", "gemini-2.5-flash")
EMBED_DIM = int(os.environ.get("GST_RAG_EMBED_DIM", "768"))


class SetupError(RuntimeError):
    """Something the user has to fix (missing key or package). The message says how."""


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / max(per_minute, 1)
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
            self._next = max(now, self._next) + self.interval


def _client():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SetupError("GEMINI_API_KEY is empty. Put it in .env (GEMINI_API_KEY=...).")
    try:
        from google import genai
    except ImportError as e:
        raise SetupError('google-genai is not installed. Run: pip install -e ".[gemini]"') from e
    return genai.Client(api_key=key)


def _retry(fn, attempts: int = 6, base: float = 4.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # the SDK raises its own error types; retry only on quota and server errors
            msg = str(e)
            transient = re.search(r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|deadline", msg, re.I)
            if not transient or i == attempts - 1:
                raise
            delay = base * (2**i)
            m = re.search(r"retry in ([\d.]+)s", msg)
            if m:
                delay = max(delay, float(m.group(1)) + 1)
            time.sleep(min(delay, 90))


class GeminiEmbedder:
    """Gemini embeddings with separate task types for documents and queries, normalised to unit length."""

    def __init__(self, cache: Cache, model: str = EMBED_MODEL, dim: int = EMBED_DIM, per_minute: int = 90) -> None:
        self.cache, self.model, self.dim = cache, model, dim
        self.name = f"{model}@{dim}"
        self._client = None
        self._limit = RateLimiter(per_minute)

    def _embed_batch(self, texts: list[str], task: str) -> list[list[float]]:
        from google.genai import types

        if self._client is None:
            self._client = _client()
        self._limit.wait()
        resp = _retry(lambda: self._client.models.embed_content(
            model=self.model, contents=texts,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim)))
        return [e.values for e in resp.embeddings]

    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT", batch: int = 50) -> np.ndarray:
        out: list[list[float] | None] = [None] * len(texts)
        todo = []
        for i, t in enumerate(texts):
            hit = self.cache.get(Cache.key("embed", self.name, task, t))
            if hit is not None:
                out[i] = hit
            else:
                todo.append(i)
        for s in range(0, len(todo), batch):
            idx = todo[s : s + batch]
            vecs = self._embed_batch([texts[i] for i in idx], task)
            for i, v in zip(idx, vecs):
                out[i] = v
                self.cache.put(Cache.key("embed", self.name, task, texts[i]), v)
        arr = np.array(out, dtype=np.float32)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts, "RETRIEVAL_QUERY")


class LocalEmbedder:
    """A sentence-transformers model (the base bge-small, or our fine-tuned copy). Runs on the CPU, no API calls."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, path: str, cache: Cache | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.path = path
        self.name = f"local:{path}"
        self.model = SentenceTransformer(path, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.QUERY_PREFIX + t for t in texts], normalize_embeddings=True, batch_size=32, show_progress_bar=False)


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests: no network, no model download."""

    name = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        import zlib

        from .text import tokenize

        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            # crc32, not hash(): Python randomises str hashes per process, which made tests pass or fail by luck
            v[zlib.crc32(tok.encode("utf-8")) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    embed_queries = embed_documents


class GeminiText:
    """Text generation with caching. temperature 0 so cached answers equal what a re-run would produce."""

    def __init__(self, cache: Cache, model: str = GEN_MODEL, per_minute: int = 9) -> None:
        self.cache, self.model = cache, model
        self.name = model
        self._client = None
        self._limit = RateLimiter(per_minute)
        self.calls = 0

    def complete(self, prompt: str, system: str = "", json_mode: bool = False, kind: str = "gen") -> str:
        key = Cache.key(kind, self.model, system, prompt, str(json_mode))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        from google.genai import types

        if self._client is None:
            self._client = _client()
        config = types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system or None,
            response_mime_type="application/json" if json_mode else None,
            # 2.5 models accept a thinking budget of 0 (fast, cheap); newer models reject the field, so only send it there
            thinking_config=types.ThinkingConfig(thinking_budget=0) if "2.5" in self.model else None,
        )
        self._limit.wait()
        resp = _retry(lambda: self._client.models.generate_content(model=self.model, contents=prompt, config=config))
        self.calls += 1
        text = resp.text or ""
        self.cache.put(key, text)
        return text
