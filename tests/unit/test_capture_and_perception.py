"""Unit tests for Subsystems 1-3: capture, LatestFrameBuffer, selection, events & scheduler."""

from __future__ import annotations

import threading
import time

from capture.frame_buffer import FIFOFrameBuffer, LatestFrameBuffer, ScreenFrame, SnapshotRingBuffer
from capture.screen import (
    DEFAULT_THUMB_H,
    DEFAULT_THUMB_W,
    ScreenCapture,
    SyntheticCaptureBackend,
    make_grayscale_thumbnail_from_rgb,
)
from config.policies import EventPriority, EventType
from perception.event_detector import DetectedEvent, EventDetector
from perception.frame_selector import SmartFrameSelector
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler


def _make_frame(frame_id: int, ts: float, fill: int = 100, window: str = "Chrome", meta: dict | None = None) -> ScreenFrame:
    w, h = DEFAULT_THUMB_W, DEFAULT_THUMB_H
    rgb = bytes([fill] * (w * h * 3))
    thumb = make_grayscale_thumbnail_from_rgb(rgb, w, h, w, h)
    return ScreenFrame(
        frame_id=frame_id,
        timestamp=ts,
        wall_time=time.time(),
        width=w,
        height=h,
        image=rgb,
        active_window=window,
        backend="test",
        thumbnail=thumb,
        thumb_width=w,
        thumb_height=h,
        metadata=meta or {},
    )


def test_latest_frame_buffer_capacity_one_overwrites_stale():
    buf = LatestFrameBuffer()
    assert buf.capacity == 1
    assert not buf.push(_make_frame(1, 1.0))
    assert buf.push(_make_frame(2, 2.0))
    assert buf.push(_make_frame(3, 3.0))
    assert buf.size == 1
    latest = buf.pop_latest(timeout=0)
    assert latest is not None and latest.frame_id == 3
    assert buf.size == 0
    stats = buf.stats()
    assert stats["pushed"] == 3 and stats["overwritten"] == 2 and stats["consumed"] == 1


def test_latest_frame_buffer_concurrent_producer_consumer():
    buf = LatestFrameBuffer()
    seen_ids: list[int] = []
    done = threading.Event()

    def producer() -> None:
        for i in range(1, 61):
            buf.push(_make_frame(i, time.perf_counter()))
            time.sleep(0.001)
        done.set()

    t = threading.Thread(target=producer)
    t.start()
    while not done.is_set() or buf.size > 0:
        f = buf.pop_latest(timeout=0.02)
        if f is not None:
            seen_ids.append(f.frame_id)
            time.sleep(0.01)
    t.join()
    assert seen_ids == sorted(seen_ids)
    assert buf.stats()["overwritten"] > 0


def test_snapshot_ring_buffer_bounds_and_nearest():
    ring = SnapshotRingBuffer(capacity=3)
    for i in range(5):
        ring.add(_make_frame(i + 1, float(i * 10)))
    assert ring.size == 3
    assert [f.frame_id for f in ring.recent()] == [3, 4, 5]
    nearest = ring.find_nearest(31.0)
    assert nearest is not None and nearest.frame_id == 4


def test_screen_capture_recovers_from_transient_failure():
    backend = SyntheticCaptureBackend()
    backend.inject_failures(2)
    cap = ScreenCapture(target_fps=60.0, backend=backend, max_consecutive_failures=5)
    buf = LatestFrameBuffer()
    cap.start_background(buffer=buf)
    time.sleep(0.15)
    cap.stop()
    assert cap.total_failures >= 2
    assert cap.total_captured > 0


def test_smart_frame_selector_filters_static_and_triggers_periodic_refresh():
    sel = SmartFrameSelector(pixel_diff_threshold=0.03, periodic_refresh_s=2.0)
    c1 = sel.evaluate(_make_frame(1, 0.0, fill=100))
    assert c1.selected and "initial_frame" in c1.reasons

    # Identical frame within periodic window -> skipped.
    c2 = sel.evaluate(_make_frame(2, 0.1, fill=100))
    assert not c2.selected

    # Tiny noise below threshold -> skipped.
    c3 = sel.evaluate(_make_frame(3, 0.2, fill=102))
    assert not c3.selected

    # Window change -> selected immediately.
    c4 = sel.evaluate(_make_frame(4, 0.3, fill=102, window="Notepad"))
    assert c4.selected and "active_window_changed" in c4.reasons

    # Static after periodic_refresh_s -> selected via periodic_refresh.
    c5 = sel.evaluate(_make_frame(5, 2.5, fill=102, window="Notepad"))
    assert c5.selected and "periodic_refresh" in c5.reasons


def test_bounded_event_queue_priority_coalescing_aging_and_deadline():
    policy = EventPolicy(aging_boost_per_second=20.0, deadline_urgency_window_s=2.0, coalesce_window_s=0.3)
    q = BoundedEventQueue(capacity=2, policy=policy)

    # Coalescing rapid layout changes.
    e1 = DetectedEvent("e1", 1.0, EventType.LAYOUT_CHANGE, EventPriority.MEDIUM, "Chrome", 0.8, 11.0, 1)
    e2 = DetectedEvent("e2", 1.1, EventType.LAYOUT_CHANGE, EventPriority.MEDIUM, "Chrome", 0.8, 11.1, 2)
    assert q.push(e1, now=1.0) == "enqueued"
    assert q.push(e2, now=1.1) == "coalesced"
    assert q.size == 1

    # Aging & deadline urgency lift old low-priority event above fresh medium event.
    low_old = DetectedEvent("e_low", 1.0, EventType.MINOR_TEXT_CHANGE, EventPriority.LOW, "Chrome", 0.7, 6.5, 3)
    med_new = DetectedEvent("e_med", 5.8, EventType.POPUP_DISAPPEARED, EventPriority.MEDIUM, "Chrome", 0.9, 15.8, 4)
    q2 = BoundedEventQueue(capacity=4, policy=policy)
    q2.push(low_old, now=1.0)
    q2.push(med_new, now=5.8)
    popped = q2.pop_batch(max_items=2, now=6.0)
    assert popped[0].event_id == "e_low"  # Aged + approaching deadline wins (no starvation).

    # Capacity eviction drops low priority when critical arrives.
    q3 = BoundedEventQueue(capacity=2, policy=policy)
    q3.push(DetectedEvent("l1", 1.0, EventType.MINOR_TEXT_CHANGE, EventPriority.LOW, "A", 0.6, 20.0, 1), now=1.0)
    q3.push(DetectedEvent("l2", 1.0, EventType.MINOR_TEXT_CHANGE, EventPriority.LOW, "B", 0.6, 20.0, 2), now=1.0)
    crit = DetectedEvent("c1", 1.1, EventType.ERROR_DIALOG, EventPriority.CRITICAL, "Err", 0.99, 20.0, 3)
    assert q3.push(crit, now=1.1) == "evicted_old"
    assert q3.size == 2
    assert q3.pop_batch(1, now=1.2)[0].event_id == "c1"


def test_adaptive_scheduler_preserves_transient_popup_while_overwriting_frames():
    sched = AdaptiveEventScheduler()
    sched.ingest_frame(_make_frame(1, 0.0, fill=100, window="Chrome"))
    # Short-lived error popup appears on frame 2 and disappears on frame 3.
    sched.ingest_frame(
        _make_frame(
            2,
            0.033,
            fill=220,
            window="Error Dialog",
            meta={"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value},
        )
    )
    sched.ingest_frame(_make_frame(3, 0.066, fill=100, window="Chrome"))

    pkg = sched.next_package(timeout=0, now=0.1)
    assert pkg is not None
    assert pkg.latest_frame is not None and pkg.latest_frame.frame_id == 3  # Fresh frame!
    assert any(e.event_type == EventType.ERROR_DIALOG for e in pkg.important_events)  # Transient preserved!
