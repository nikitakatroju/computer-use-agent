"""Bounded priority event queue with coalescing, expiry, and starvation prevention."""

from __future__ import annotations

import threading
import time

from perception.event_detector import DetectedEvent
from scheduler.event_policy import EventPolicy


class BoundedEventQueue:
    """Thread-safe bounded queue storing important transient events separately from frames."""

    def __init__(
        self,
        capacity: int = 64,
        policy: EventPolicy | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("BoundedEventQueue capacity must be > 0")
        self.capacity = capacity
        self.policy = policy or EventPolicy()
        self._items: list[DetectedEvent] = []
        self._lock = threading.Lock()

        self.total_enqueued = 0
        self.total_coalesced = 0
        self.total_expired = 0
        self.total_dropped = 0
        self.total_dequeued = 0
        self.peak_size = 0

    def _prune_expired_locked(self, now: float) -> int:
        before = len(self._items)
        self._items = [e for e in self._items if not e.is_expired(now)]
        expired = before - len(self._items)
        self.total_expired += expired
        return expired

    def push(self, event: DetectedEvent, now: float | None = None) -> str:
        """Enqueue event. Returns one of: 'enqueued', 'coalesced', 'dropped_new', 'evicted_old'."""
        ts = time.perf_counter() if now is None else now
        with self._lock:
            self._prune_expired_locked(ts)

            # Try coalescing with most recent matching event.
            for idx in range(len(self._items) - 1, -1, -1):
                existing = self._items[idx]
                if self.policy.can_coalesce(existing, event):
                    existing.timestamp = event.timestamp
                    existing.expiry = max(existing.expiry, event.expiry)
                    existing.frame_id = event.frame_id
                    if event.snapshot is not None:
                        existing.snapshot = event.snapshot
                    existing.coalesced_count += 1
                    existing.details.update(event.details)
                    self.total_coalesced += 1
                    return "coalesced"

            status = "enqueued"
            if len(self._items) >= self.capacity:
                # Evict lowest effective priority item; never drop critical for noise.
                victim_idx = min(
                    range(len(self._items)),
                    key=lambda i: (
                        self.policy.effective_priority(self._items[i], ts),
                        self._items[i].timestamp,
                    ),
                )
                victim_score = self.policy.effective_priority(self._items[victim_idx], ts)
                incoming_score = self.policy.effective_priority(event, ts)
                if incoming_score >= victim_score:
                    self._items.pop(victim_idx)
                    self.total_dropped += 1
                    status = "evicted_old"
                else:
                    self.total_dropped += 1
                    return "dropped_new"

            self._items.append(event)
            self.total_enqueued += 1
            if len(self._items) > self.peak_size:
                self.peak_size = len(self._items)
            return status

    def pop_batch(
        self,
        max_items: int = 8,
        now: float | None = None,
        min_priority: int = 0,
    ) -> list[DetectedEvent]:
        """Return up to max_items highest effective-priority non-expired events."""
        ts = time.perf_counter() if now is None else now
        with self._lock:
            self._prune_expired_locked(ts)
            if not self._items:
                return []
            eligible = [e for e in self._items if int(e.priority) >= min_priority]
            if not eligible:
                return []
            eligible.sort(
                key=lambda e: (-self.policy.effective_priority(e, ts), e.timestamp)
            )
            chosen = eligible[:max_items]
            chosen_ids = {e.event_id for e in chosen}
            self._items = [e for e in self._items if e.event_id not in chosen_ids]
            self.total_dequeued += len(chosen)
            return chosen

    def peek_all(self, now: float | None = None) -> list[DetectedEvent]:
        ts = time.perf_counter() if now is None else now
        with self._lock:
            self._prune_expired_locked(ts)
            return sorted(
                self._items,
                key=lambda e: (-self.policy.effective_priority(e, ts), e.timestamp),
            )

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._items)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._items),
                "capacity": self.capacity,
                "peak_size": self.peak_size,
                "enqueued": self.total_enqueued,
                "coalesced": self.total_coalesced,
                "expired": self.total_expired,
                "dropped": self.total_dropped,
                "dequeued": self.total_dequeued,
            }
