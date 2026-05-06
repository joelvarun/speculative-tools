"""
Result cache for speculative tool executions.

Provides a TTL-based cache that stores pre-computed tool results
for quick retrieval when predictions are confirmed.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class CacheEntry:
    """A cached result with metadata."""

    value: Any
    created_at: float
    ttl: float
    access_count: int = 0

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


class ResultCache:
    """
    Thread-safe TTL cache for speculative execution results.

    Entries expire after a configurable TTL to prevent stale results
    from being served when tool outputs may have changed.
    """

    def __init__(self, default_ttl: float = 30.0, max_size: int = 100):
        self._store: dict[str, CacheEntry] = {}
        self._default_ttl = default_ttl
        self._max_size = max_size
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a cached result, returning None if missing or expired."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            if entry.is_expired:
                del self._store[key]
                self._misses += 1
                return None
            entry.access_count += 1
            self._hits += 1
            return entry.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Store a result in the cache."""
        with self._lock:
            # Evict expired entries if at capacity
            if len(self._store) >= self._max_size:
                self._evict()

            self._store[key] = CacheEntry(
                value=value,
                created_at=time.time(),
                ttl=ttl or self._default_ttl,
            )

    def invalidate(self, key: str) -> bool:
        """Remove a specific entry. Returns True if it existed."""
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._store.clear()

    def _evict(self) -> None:
        """Remove expired entries, then LRU if still at capacity."""
        now = time.time()
        expired = [k for k, v in self._store.items() if v.is_expired]
        for k in expired:
            del self._store[k]

        # If still at capacity, remove least recently accessed
        if len(self._store) >= self._max_size:
            by_access = sorted(
                self._store.items(), key=lambda x: x[1].access_count
            )
            to_remove = len(self._store) - self._max_size + 1
            for k, _ in by_access[:to_remove]:
                del self._store[k]

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        return {
            "size": self.size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
        }
