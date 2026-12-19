"""State-version-aware context cache to avoid redundant AI inference calls."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    key: str
    state_version: int
    value: Any
    confidence: float
    created_at: float
    ttl_s: float

    def is_valid(self, state_version: int, now: float, min_confidence: float = 0.7) -> bool:
        return (
            self.state_version == state_version
            and self.confidence >= min_confidence
            and (now - self.created_at) <= self.ttl_s
        )


class ReasoningCache:
    """Bounded cache invalidated automatically when state_version or TTL expires."""

    def __init__(self, max_entries: int = 128, default_ttl_s: float = 3.0) -> None:
        self.max_entries = max_entries
        self.default_ttl_s = default_ttl_s
        self._store: dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def get(
        self,
        key: str,
        state_version: int,
        min_confidence: float = 0.7,
    ) -> Any | None:
        entry = self._store.get(key)
        now = time.perf_counter()
        if entry is not None and entry.is_valid(state_version, now, min_confidence):
            self.hits += 1
            return entry.value
        if entry is not None:
            self._store.pop(key, None)
        self.misses += 1
        return None

    def put(
        self,
        key: str,
        state_version: int,
        value: Any,
        confidence: float = 0.9,
        ttl_s: float | None = None,
    ) -> None:
        if len(self._store) >= self.max_entries:
            oldest_key = min(self._store, key=lambda k: self._store[k].created_at)
            self._store.pop(oldest_key, None)
        self._store[key] = CacheEntry(
            key=key,
            state_version=state_version,
            value=value,
            confidence=confidence,
            created_at=time.perf_counter(),
            ttl_s=self.default_ttl_s if ttl_s is None else ttl_s,
        )

    def clear(self) -> None:
        self._store.clear()
