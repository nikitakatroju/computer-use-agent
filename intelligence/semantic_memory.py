"""Freshness-aware semantic environment memory with relationships, invalidation, and persistence.

Tracks distinct lifetimes:
- Persistent memory (SQLite): long-lived application capabilities, state snapshots, interaction log.
- Temporary memory (in-memory): active window/page state, UI element hierarchy, short-lived coordinates.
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
    """In-memory fast state store backed by persistent SQLite storage."""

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
        self._children_index: dict[str, list[str]] = {}
        self._coord_invalidated_at: float = 0.0
        self._coords_invalidated: bool = False
        self._invalidated_element_count = 0

    def update(self, perception: PerceptionResult) -> EnvironmentState:
        """Merge a new perception result, updating hierarchy and bumping state_version on change."""
        with self._lock:
            window_changed = perception.active_window != self._state.active_window
            url_changed = perception.url != self._state.url
            app_changed = perception.application != self._state.application

            new_elements = {el.element_id: el for el in perception.elements}
            prev_sig = {
                eid: (el.name, el.role, el.bounds, el.enabled, el.visible)
                for eid, el in self._state.elements.items()
            }
            curr_sig = {
                eid: (el.name, el.role, el.bounds, el.enabled, el.visible)
                for eid, el in new_elements.items()
            }
            elements_changed = prev_sig != curr_sig

            if window_changed or url_changed or app_changed:
                self._invalidated_element_count += len(self._state.elements)
                self._coord_invalidated_at = perception.timestamp
                self._transitions.append(
                    f"{self._state.active_window!r} -> {perception.active_window!r}"
                )
            self._coords_invalidated = False

            meaningful = (
                window_changed
                or url_changed
                or app_changed
                or elements_changed
                or self._state.state_version == 0
            )
            next_version = self._state.state_version + (1 if meaningful else 0)

            # Build parent-child relationship index.
            children_index: dict[str, list[str]] = {}
            for el in perception.elements:
                if el.parent_id:
                    children_index.setdefault(el.parent_id, []).append(el.element_id)
            self._children_index = children_index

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

    def get_element(self, element_id: str) -> UIElement | None:
        with self._lock:
            return self._state.elements.get(element_id)

    def get_children(self, parent_id: str) -> list[UIElement]:
        """Return direct child UI elements for a parent container."""
        with self._lock:
            child_ids = self._children_index.get(parent_id, [])
            return [self._state.elements[cid] for cid in child_ids if cid in self._state.elements]

    def get_parent(self, element_id: str) -> UIElement | None:
        """Return the parent container UI element if recorded."""
        with self._lock:
            el = self._state.elements.get(element_id)
            if el is None or not el.parent_id:
                return None
            return self._state.elements.get(el.parent_id)

    def get_valid_elements(self, now: float | None = None) -> list[UIElement]:
        """Return only visible elements still within their semantic freshness TTL."""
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
            name_ok = (
                name is None
                or name.lower() in el.name.lower()
                or name.lower() in el.text.lower()
            )
            if role_ok and name_ok:
                matches.append(el)
        return sorted(matches, key=lambda e: (-e.confidence, e.bounds[1], e.bounds[0]))

    def find_ordinal(
        self,
        index_one_based: int,
        role: str | None = None,
        now: float | None = None,
    ) -> UIElement | None:
        """Resolve ordinal screen references such as 'the second result' (index=2)."""
        if index_one_based < 1:
            return None
        candidates = self.get_valid_elements(now=now)
        if role:
            role_l = role.lower()
            if role_l == "result":
                filtered = [
                    e for e in candidates if e.role.lower() in {"result", "link", "hyperlink", "listitem"}
                ]
            else:
                filtered = [e for e in candidates if e.role.lower() == role_l]
        else:
            filtered = candidates
        # Visual reading order: top-to-bottom, then left-to-right.
        ordered = sorted(filtered, key=lambda e: (e.bounds[1], e.bounds[0]))
        if index_one_based <= len(ordered):
            return ordered[index_one_based - 1]
        return None

    def are_coordinates_fresh(self, element: UIElement, now: float | None = None) -> bool:
        """Return True only if element coordinates have not expired or been invalidated."""
        ref = time.perf_counter() if now is None else now
        with self._lock:
            if self._coords_invalidated or element.observed_at < self._coord_invalidated_at:
                return False
        return (ref - element.observed_at) <= self.coord_ttl_s

    def are_state_coordinates_fresh(self, now: float | None = None) -> bool:
        """Return True only if the current environment snapshot's raw coordinates are still fresh."""
        ref = time.perf_counter() if now is None else now
        with self._lock:
            if self._coords_invalidated or self._state.timestamp < self._coord_invalidated_at:
                return False
            age = max(0.0, ref - self._state.timestamp)
        return age <= self.coord_ttl_s

    def invalidate_coordinates(self, clear_elements: bool = False) -> None:
        """Mark all cached screen coordinates stale and bump state_version.

        By default preserves semantic element structure while forbidding raw
        coordinate reuse until re-observed; pass clear_elements=True on hard screen wipe.
        """
        with self._lock:
            self._coord_invalidated_at = time.perf_counter()
            self._coords_invalidated = True
            self._invalidated_element_count += len(self._state.elements)
            if clear_elements:
                self._state.elements.clear()
                self._children_index.clear()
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

    def memory_summary(self) -> dict[str, Any]:
        """Inspect separation between temporary live state and persistent memory."""
        with self._lock:
            return {
                "temporary": {
                    "state_version": self._state.state_version,
                    "application": self._state.application,
                    "active_window": self._state.active_window,
                    "element_count": len(self._state.elements),
                    "relationship_parents": len(self._children_index),
                    "state_age_s": round(self._state.age(), 4),
                    "invalidated_elements_total": self._invalidated_element_count,
                },
                "persistent": {
                    "known_applications": dict(self._app_capabilities),
                    "recent_interactions_count": len(self.repository.get_recent_actions(limit=50)),
                },
            }

    @property
    def invalidated_count(self) -> int:
        with self._lock:
            return self._invalidated_element_count
