"""Unified UI element schema shared across accessibility, DOM, OCR, and vision sources."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class UIElement:
    """Normalized representation of an on-screen UI element."""

    element_id: str
    role: str
    name: str
    bounds: tuple[int, int, int, int]   # (left, top, right, bottom)
    source: str                         # accessibility | dom | ocr | vision | synthetic
    confidence: float = 1.0
    text: str = ""
    enabled: bool = True
    visible: bool = True
    focused: bool = False
    parent_id: str | None = None
    actions: list[str] = field(default_factory=list)
    observed_at: float = field(default_factory=time.perf_counter)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.bounds
        return ((l + r) // 2, (t + b) // 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.element_id,
            "role": self.role,
            "name": self.name,
            "text": self.text,
            "enabled": self.enabled,
            "visible": self.visible,
            "focused": self.focused,
            "bounds": list(self.bounds),
            "source": self.source,
            "confidence": self.confidence,
            "parent_id": self.parent_id,
            "actions": list(self.actions),
        }


@dataclass
class PerceptionResult:
    """Structured perception output for a single observation cycle."""

    timestamp: float
    active_window: str
    application: str
    screen_state: str
    elements: list[UIElement] = field(default_factory=list)
    url: str = ""
    state_version: int = 0
    raw_sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "active_window": self.active_window,
            "application": self.application,
            "screen_state": self.screen_state,
            "url": self.url,
            "state_version": self.state_version,
            "elements": [e.to_dict() for e in self.elements],
            "raw_sources": list(self.raw_sources),
        }
