"""Event detection converting visual, window, and metadata signals into typed events."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from capture.frame_buffer import ScreenFrame
from config.policies import DEFAULT_EVENT_PRIORITIES, EventPriority, EventType
from perception.frame_selector import FrameComparison


@dataclass
class DetectedEvent:
    """Structured event preserved separately from the capacity-1 latest-frame buffer."""

    event_id: str
    timestamp: float
    event_type: EventType
    priority: EventPriority
    window: str
    confidence: float
    expiry: float
    frame_id: int
    snapshot: ScreenFrame | None = None
    coalesced_count: int = 1
    details: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: float) -> bool:
        return now >= self.expiry


class EventDetector:
    """Lightweight event detector running on every captured frame (even skipped ones).

    Ensures transient popups, dialogs, and window switches are captured in the
    bounded event queue even when AI perception is running much slower than capture.
    """

    def __init__(
        self,
        major_change_threshold: float = 0.15,
        layout_change_threshold: float = 0.06,
        minor_change_threshold: float = 0.015,
        cursor_noise_ceiling: float = 0.008,
        default_ttl_s: float = 10.0,
        retain_snapshots_for_priority: EventPriority = EventPriority.HIGH,
    ) -> None:
        self.major_change_threshold = major_change_threshold
        self.layout_change_threshold = layout_change_threshold
        self.minor_change_threshold = minor_change_threshold
        self.cursor_noise_ceiling = cursor_noise_ceiling
        self.default_ttl_s = default_ttl_s
        self.retain_snapshots_for_priority = retain_snapshots_for_priority
        self._id_seq = itertools.count(1)
        self._prev_popup_active = False

    def _make_event(
        self,
        event_type: EventType,
        frame: ScreenFrame,
        confidence: float,
        details: dict[str, Any] | None = None,
        priority_override: EventPriority | None = None,
    ) -> DetectedEvent:
        priority = priority_override or DEFAULT_EVENT_PRIORITIES[event_type]
        snapshot = frame if priority >= self.retain_snapshots_for_priority else None
        return DetectedEvent(
            event_id=f"evt_{next(self._id_seq):06d}",
            timestamp=frame.timestamp,
            event_type=event_type,
            priority=priority,
            window=frame.active_window,
            confidence=confidence,
            expiry=frame.timestamp + self.default_ttl_s,
            frame_id=frame.frame_id,
            snapshot=snapshot,
            details=details or {},
        )

    def detect(
        self,
        frame: ScreenFrame,
        comparison: FrameComparison,
    ) -> list[DetectedEvent]:
        """Inspect frame metadata and visual comparison to emit zero or more events."""
        events: list[DetectedEvent] = []
        meta = frame.metadata

        # 1. Explicit semantic signals from accessibility/DOM/synthetic hints.
        hint_type = meta.get("event_hint")
        if hint_type:
            try:
                et = EventType(hint_type)
                events.append(
                    self._make_event(
                        et,
                        frame,
                        confidence=float(meta.get("confidence", 0.95)),
                        details={"source": "hint", **meta.get("event_details", {})},
                    )
                )
            except ValueError:
                pass

        # 2. Popup appearance/disappearance tracking (heuristic + hint).
        popup_active = bool(meta.get("popup_active", False))
        if popup_active and not self._prev_popup_active:
            et = EventType.ERROR_DIALOG if meta.get("popup_kind") == "error" else (
                EventType.CONFIRMATION_DIALOG if meta.get("popup_kind") == "confirm"
                else EventType.POPUP_APPEARED
            )
            events.append(
                self._make_event(
                    et,
                    frame,
                    confidence=0.92,
                    details={"popup_kind": meta.get("popup_kind", "generic")},
                )
            )
        elif not popup_active and self._prev_popup_active:
            events.append(self._make_event(EventType.POPUP_DISAPPEARED, frame, confidence=0.90))
        self._prev_popup_active = popup_active

        # 3. Window title transitions.
        if comparison.window_changed and "initial_frame" not in comparison.reasons:
            lower = frame.active_window.lower()
            if any(k in lower for k in ("error", "exception", "alert", "warning")):
                events.append(
                    self._make_event(
                        EventType.ERROR_DIALOG,
                        frame,
                        confidence=0.80,
                        details={"window": frame.active_window},
                    )
                )
            elif any(k in lower for k in ("confirm", "permission", "delete", "save as")):
                events.append(
                    self._make_event(
                        EventType.CONFIRMATION_DIALOG,
                        frame,
                        confidence=0.80,
                        details={"window": frame.active_window},
                    )
                )
            else:
                events.append(
                    self._make_event(
                        EventType.ACTIVE_WINDOW_CHANGED,
                        frame,
                        confidence=0.98,
                        details={"window": frame.active_window},
                    )
                )

        # 4. Visual magnitude classification (if not already emitted via hint/popup).
        if not events:
            if comparison.periodic_refresh and "periodic_refresh" in comparison.reasons:
                events.append(
                    self._make_event(
                        EventType.PERIODIC_REFRESH,
                        frame,
                        confidence=1.0,
                        details={"elapsed_s": round(comparison.elapsed_since_last, 3)},
                    )
                )
            elif comparison.pixel_diff >= self.major_change_threshold or (
                comparison.changed_ratio >= 0.25 and comparison.ssim_proxy < 0.80
            ):
                events.append(
                    self._make_event(
                        EventType.MAJOR_VISUAL_CHANGE,
                        frame,
                        confidence=min(0.95, 0.6 + comparison.changed_ratio),
                        details={
                            "pixel_diff": round(comparison.pixel_diff, 4),
                            "changed_ratio": round(comparison.changed_ratio, 4),
                            "ssim": round(comparison.ssim_proxy, 4),
                        },
                    )
                )
            elif comparison.pixel_diff >= self.layout_change_threshold or comparison.dhash_distance >= 8:
                events.append(
                    self._make_event(
                        EventType.LAYOUT_CHANGE,
                        frame,
                        confidence=0.75,
                        details={
                            "pixel_diff": round(comparison.pixel_diff, 4),
                            "dhash_distance": comparison.dhash_distance,
                        },
                    )
                )
            elif comparison.pixel_diff >= self.minor_change_threshold:
                events.append(
                    self._make_event(
                        EventType.MINOR_TEXT_CHANGE,
                        frame,
                        confidence=0.60,
                        details={"pixel_diff": round(comparison.pixel_diff, 4)},
                    )
                )
            elif 0.0 < comparison.changed_ratio <= self.cursor_noise_ceiling:
                # Track as very low priority noise (does not wake perception alone).
                events.append(
                    self._make_event(
                        EventType.CURSOR_MOVEMENT,
                        frame,
                        confidence=0.50,
                        details={"changed_ratio": round(comparison.changed_ratio, 4)},
                    )
                )

        # Deduplicate same EventType emitted by multiple signals on the same frame
        # (e.g., hint + popup_active + window title all signaling ERROR_DIALOG).
        deduped: dict[EventType, DetectedEvent] = {}
        for ev in events:
            prev = deduped.get(ev.event_type)
            if prev is None or (ev.priority, ev.confidence) > (prev.priority, prev.confidence):
                deduped[ev.event_type] = ev
        return list(deduped.values())
