"""Event scheduling policy: effective priority with aging, deadline urgency, and coalescing."""

from __future__ import annotations

from config.policies import COALESCEABLE_EVENTS, EventPriority, EventType
from perception.event_detector import DetectedEvent


class EventPolicy:
    """Computes effective scheduling scores, deadline urgency, and coalescing rules."""

    def __init__(
        self,
        aging_boost_per_second: float = 10.0,
        deadline_urgency_window_s: float = 2.0,
        deadline_urgency_max_boost: float = 25.0,
        coalesce_window_s: float = 0.25,
        task_boost_types: set[EventType] | None = None,
        task_boost_amount: float = 15.0,
    ) -> None:
        self.aging_boost_per_second = aging_boost_per_second
        self.deadline_urgency_window_s = max(0.0, deadline_urgency_window_s)
        self.deadline_urgency_max_boost = max(0.0, deadline_urgency_max_boost)
        self.coalesce_window_s = coalesce_window_s
        self.task_boost_types: set[EventType] = set(task_boost_types or set())
        self.task_boost_amount = task_boost_amount

    def effective_priority(self, event: DetectedEvent, now: float) -> float:
        """Base priority + task boost + aging boost + approaching-deadline urgency."""
        age_s = max(0.0, now - event.timestamp)
        task_boost = self.task_boost_amount if event.event_type in self.task_boost_types else 0.0
        aging_boost = age_s * self.aging_boost_per_second

        deadline_boost = 0.0
        remaining_s = event.expiry - now
        if self.deadline_urgency_window_s > 0 and 0.0 < remaining_s <= self.deadline_urgency_window_s:
            urgency = 1.0 - (remaining_s / self.deadline_urgency_window_s)
            deadline_boost = urgency * self.deadline_urgency_max_boost

        return float(event.priority) + task_boost + aging_boost + deadline_boost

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
