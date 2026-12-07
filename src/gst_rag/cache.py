"""A small on-disk cache for model calls (embeddings, answers, judgements).

Every model call in this project goes through it, keyed by a hash of (kind, model, input). Re-running an evaluation
therefore costs nothing and gives the same numbers, which is what makes the results reproducible.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path


class Cache:
    def __init__(self, path: Path | str = "data/cache.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._db.commit()

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()


class NullCache(Cache):
    """For tests: stores nothing."""

    def __init__(self) -> None:  # noqa: D401 - no database
        pass

    def get(self, key: str):
        return None

    def put(self, key: str, value) -> None:
        return None
