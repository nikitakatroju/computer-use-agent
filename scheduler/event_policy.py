"""Event scheduling policy: effective priority with aging, expiry, and coalescing."""

from __future__ import annotations

from config.policies import COALESCEABLE_EVENTS, EventPriority, EventType
from perception.event_detector import DetectedEvent


class EventPolicy:
    """Computes effective scheduling scores and coalescing decisions."""

    def __init__(
        self,
        aging_boost_per_second: float = 10.0,
        coalesce_window_s: float = 0.25,
        task_boost_types: set[EventType] | None = None,
        task_boost_amount: float = 15.0,
    ) -> None:
        self.aging_boost_per_second = aging_boost_per_second
        self.coalesce_window_s = coalesce_window_s
        self.task_boost_types: set[EventType] = set(task_boost_types or set())
        self.task_boost_amount = task_boost_amount

    def effective_priority(self, event: DetectedEvent, now: float) -> float:
        """Base priority + task-aware boost + aging boost to prevent starvation."""
        age_s = max(0.0, now - event.timestamp)
        boost = self.task_boost_amount if event.event_type in self.task_boost_types else 0.0
        return float(event.priority) + boost + (age_s * self.aging_boost_per_second)

    def can_coalesce(self, existing: DetectedEvent, incoming: DetectedEvent) -> bool:
        """Return True if two events can safely merge into a single updated record."""
        if existing.event_type != incoming.event_type:
            return False
        if existing.event_type not in COALESCEABLE_EVENTS:
            return False
        if existing.window != incoming.window:
            return False
        return (incoming.timestamp - existing.timestamp) <= self.coalesce_window_s

    def is_critical_or_high(self, event: DetectedEvent) -> bool:
        return event.priority >= EventPriority.HIGH
