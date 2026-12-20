"""Adaptive Event Scheduler combining LatestFrameBuffer + BoundedEventQueue."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from capture.frame_buffer import LatestFrameBuffer, ScreenFrame, SnapshotRingBuffer
from config.policies import EventPriority, EventType
from perception.event_detector import DetectedEvent, EventDetector
from perception.frame_selector import FrameComparison, SmartFrameSelector
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue


@dataclass
class PerceptionPackage:
    """Bundle handed to the environment memory & reasoning layers each cycle."""

    timestamp: float
    latest_frame: ScreenFrame | None
    important_events: list[DetectedEvent]
    recent_snapshots: list[ScreenFrame]
    current_ui_state: dict[str, Any] = field(default_factory=dict)
    refresh_required: bool = False
    comparison: FrameComparison | None = None


class AdaptiveEventScheduler:
    """Coordinates fast-path frame ingestion with slower adaptive perception consumption.

    Producer (30 FPS capture thread) calls ``ingest_frame(frame)`` which:
      1. Updates the capacity-1 LatestFrameBuffer (never builds an unbounded backlog).
      2. Runs lightweight change selection and transient event detection.
      3. Preserves important events (popups, dialogs, window changes) in BoundedEventQueue.
      4. Retains selected snapshots in a small SnapshotRingBuffer.

    Consumer (e.g., 2 FPS AI perception loop) calls ``next_package()`` which returns:
      - The newest available frame
      - All high-priority/aged events that occurred since the previous cycle
      - Relevant recent snapshots
    """

    def __init__(
        self,
        frame_buffer: LatestFrameBuffer | None = None,
        selector: SmartFrameSelector | None = None,
        detector: EventDetector | None = None,
        event_queue: BoundedEventQueue | None = None,
        snapshot_ring: SnapshotRingBuffer | None = None,
        max_events_per_package: int = 16,
    ) -> None:
        self.frame_buffer = frame_buffer or LatestFrameBuffer()
        self.selector = selector or SmartFrameSelector()
        self.detector = detector or EventDetector()
        self.event_queue = event_queue or BoundedEventQueue(policy=EventPolicy())
        self.snapshot_ring = snapshot_ring or SnapshotRingBuffer(capacity=8)
        self.max_events_per_package = max_events_per_package
        self._ingest_lock = threading.Lock()
        self._last_comparison: FrameComparison | None = None
        self.ingested_frames = 0
        self.packages_emitted = 0

    def ingest_frame(
        self,
        frame: ScreenFrame,
        semantic_changed: bool = False,
    ) -> tuple[bool, list[DetectedEvent]]:
        """Thread-safely ingest one captured frame. Returns (overwrote_previous, detected_events)."""
        with self._ingest_lock:
            self.ingested_frames += 1
            overwrote = self.frame_buffer.push(frame)

            comparison = self.selector.evaluate(frame, semantic_changed=semantic_changed)
            self._last_comparison = comparison
            events = self.detector.detect(frame, comparison)

            for event in events:
                # Skip ultra-noisy cursor-movement events from crowding out real events
                if event.priority >= EventPriority.LOW:
                    self.event_queue.push(event, now=frame.timestamp)
                if event.priority >= EventPriority.HIGH:
                    self.snapshot_ring.add(frame)

            if comparison.selected and not events:
                self.snapshot_ring.add(frame)

            return overwrote, events

    def next_package(
        self,
        timeout: float | None = None,
        now: float | None = None,
        current_ui_state: dict[str, Any] | None = None,
    ) -> PerceptionPackage | None:
        """Assemble the next perception package with the latest frame + preserved events."""
        frame = self.frame_buffer.pop_latest(timeout=timeout)
        ts = time.perf_counter() if now is None else now
        events = self.event_queue.pop_batch(
            max_items=self.max_events_per_package,
            now=ts,
            min_priority=int(EventPriority.LOW),
        )
        if frame is None and not events:
            return None

        refresh_required = any(
            e.event_type
            in {
                EventType.ACTIVE_WINDOW_CHANGED,
                EventType.ERROR_DIALOG,
                EventType.CONFIRMATION_DIALOG,
                EventType.POPUP_APPEARED,
                EventType.PAGE_NAVIGATION,
                EventType.PERIODIC_REFRESH,
            }
            for e in events
        )
        self.packages_emitted += 1
        return PerceptionPackage(
            timestamp=ts,
            latest_frame=frame,
            important_events=events,
            recent_snapshots=self.snapshot_ring.recent(4),
            current_ui_state=current_ui_state or {},
            refresh_required=refresh_required,
            comparison=self._last_comparison,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "ingested_frames": self.ingested_frames,
            "packages_emitted": self.packages_emitted,
            "selection_rate": round(self.selector.selection_rate, 4),
            "frame_buffer": self.frame_buffer.stats(),
            "event_queue": self.event_queue.stats(),
            "snapshot_ring_size": self.snapshot_ring.size,
        }
