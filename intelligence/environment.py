"""Current environment state model with version tracking and freshness checks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from perception.vision import UIElement


@dataclass
class EnvironmentState:
    """Snapshot of the active desktop/browser environment."""

    state_version: int = 0
    timestamp: float = field(default_factory=time.perf_counter)
    application: str = "Unknown"
    active_window: str = ""
    screen_state: str = "unknown"
    url: str = ""
    focused_element_id: str | None = None
    elements: dict[str, UIElement] = field(default_factory=dict)
    recent_transitions: list[str] = field(default_factory=list)

    def age(self, now: float | None = None) -> float:
        ref = time.perf_counter() if now is None else now
        return max(0.0, ref - self.timestamp)
