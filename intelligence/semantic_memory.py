"""Freshness-aware semantic environment memory with invalidation and versioning.

Tracks distinct lifetimes:
- Application capabilities (long)
- Current page/window state (short)
- UI elements & coordinates (very short; invalidated on window/UI changes)
- Interaction history (persisted via MemoryRepository/SQLite)
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any

from intelligence.environment import EnvironmentState
from perception.vision import PerceptionResult, UIElement
from storage.memory_repository import MemoryRepository


class SemanticEnvironmentMemory:
    """In-memory fast state store backed by optional SQLite persistence."""

    def __init__(
        self,
        repository: MemoryRepository | None = None,
        element_ttl_s: float = 2.0,
        coord_ttl_s: float = 0.5,
        max_transitions: int = 20,
    ) -> None:
        self._lock = threading.Lock()
        self.repository = repository or MemoryRepository()
        self.element_ttl_s = element_ttl_s
        self.coord_ttl_s = coord_ttl_s
        self._state = EnvironmentState()
        self._app_capabilities: dict[str, list[str]] = {}
        self._transitions: collections.deque[str] = collections.deque(maxlen=max_transitions)
        self._invalidated_element_count = 0

    def update(self, perception: PerceptionResult) -> EnvironmentState:
        """Merge a new perception result, bumping state_version on meaningful changes."""
        with self._lock:
            window_changed = perception.active_window != self._state.active_window
            url_changed = perception.url != self._state.url
            app_changed = perception.application != self._state.application

            new_elements = {el.element_id: el for el in perception.elements}
            prev_ids = set(self._state.elements.keys())
            curr_ids = set(new_elements.keys())
            elements_changed = prev_ids != curr_ids

            if window_changed or url_changed or app_changed:
                self._invalidated_element_count += len(self._state.elements)
                self._transitions.append(
                    f"{self._state.active_window!r} -> {perception.active_window!r}"
                )

            meaningful = window_changed or url_changed or app_changed or elements_changed or self._state.state_version == 0
            next_version = self._state.state_version + (1 if meaningful else 0)

            focused_id = next((e.element_id for e in perception.elements if e.focused), None)
            self._state = EnvironmentState(
                state_version=next_version,
                timestamp=perception.timestamp,
                application=perception.application,
                active_window=perception.active_window,
                screen_state=perception.screen_state,
                url=perception.url,
                focused_element_id=focused_id,
                elements=new_elements,
                recent_transitions=list(self._transitions),
            )

            if perception.application not in self._app_capabilities:
                caps = sorted({e.source for e in perception.elements}) or ["visual"]
                self._app_capabilities[perception.application] = caps
                self.repository.save_app_capabilities(perception.application, caps)

            if meaningful:
                self.repository.log_state(
                    state_version=next_version,
                    active_window=perception.active_window,
                    application=perception.application,
                    url=perception.url,
                    element_count=len(new_elements),
                )

            return self._state

    def get_state(self) -> EnvironmentState:
        with self._lock:
            return self._state

    def get_valid_elements(self, now: float | None = None) -> list[UIElement]:
        """Return only elements that are still within their freshness TTL."""
        ref = time.perf_counter() if now is None else now
        with self._lock:
            return [
                el
                for el in self._state.elements.values()
                if el.visible and (ref - el.observed_at) <= self.element_ttl_s
            ]

    def find_elements(
        self,
        role: str | None = None,
        name: str | None = None,
        now: float | None = None,
    ) -> list[UIElement]:
        candidates = self.get_valid_elements(now=now)
        matches: list[UIElement] = []
        for el in candidates:
            role_ok = role is None or el.role.lower() == role.lower()
            name_ok = name is None or name.lower() in el.name.lower() or name.lower() in el.text.lower()
            if role_ok and name_ok:
                matches.append(el)
        return sorted(matches, key=lambda e: -e.confidence)

    def are_coordinates_fresh(self, element: UIElement, now: float | None = None) -> bool:
        ref = time.perf_counter() if now is None else now
        return (ref - element.observed_at) <= self.coord_ttl_s

    def invalidate_coordinates(self) -> None:
        """Force coordinate expiry (e.g., after scroll or window move)."""
        with self._lock:
            self._invalidated_element_count += len(self._state.elements)
            self._state.elements.clear()
            self._state.state_version += 1

    def record_interaction(
        self,
        action: str,
        status: str,
        instruction_id: str = "",
        instruction_version: int = 0,
        command_id: str = "",
        target: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
    ) -> None:
        self.repository.log_action(
            action=action,
            status=status,
            instruction_id=instruction_id,
            instruction_version=instruction_version,
            command_id=command_id,
            target=target,
            outcome=outcome,
        )

    def recent_interactions(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.repository.get_recent_actions(limit=limit)

    @property
    def invalidated_count(self) -> int:
        with self._lock:
            return self._invalidated_element_count
