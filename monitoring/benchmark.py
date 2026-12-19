"""Repeatable benchmark suite comparing FIFO vs Latest Frame vs Hybrid Scheduler.

Simulates the blueprint's canonical mismatch scenario:
  - Screen capture at ~30 FPS
  - AI perception consumer at ~2 FPS
  - Short-lived transient events (error dialog, confirmation dialog, popup, window switch)
"""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from capture.frame_buffer import FIFOFrameBuffer, LatestFrameBuffer, ScreenFrame
from capture.screen import DEFAULT_THUMB_H, DEFAULT_THUMB_W, make_grayscale_thumbnail_from_rgb
from config.policies import EventType
from monitoring.metrics import summarize_samples
from perception.event_detector import EventDetector
from perception.frame_selector import SmartFrameSelector
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler


@dataclass
class StrategyResult:
    strategy: str
    total_frames_captured: int
    total_frames_processed: int
    avg_frame_age_s: float
    p50_frame_age_s: float
    p95_frame_age_s: float
    max_frame_age_s: float
    peak_queue_size: int
    peak_mem_mb: float
    transient_events_injected: int
    transient_events_observed: int
    event_miss_rate: float
    processing_overhead_ms: float


def _build_scenario_frames(
    total_frames: int = 120,
    capture_fps: float = 30.0,
    w: int = DEFAULT_THUMB_W,
    h: int = DEFAULT_THUMB_H,
) -> tuple[list[ScreenFrame], set[int]]:
    """Pre-generate identical frames so all three strategies face the exact same workload."""
    frames: list[ScreenFrame] = []
    # Inject short-lived 1-to-2-frame transient events between 2-FPS AI ticks.
    transient_indices: dict[int, tuple[str, str, dict[str, Any]]] = {
        4: ("Error Dialog", "error_dialog", {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}),
        5: ("Error Dialog", "error_dialog", {"popup_active": True, "popup_kind": "error"}),
        21: ("Confirm Delete", "confirm_dialog", {"popup_active": True, "popup_kind": "confirm", "event_hint": EventType.CONFIRMATION_DIALOG.value}),
        37: ("Notification Popup", "popup", {"popup_active": True, "popup_kind": "generic", "event_hint": EventType.POPUP_APPEARED.value}),
        53: ("File Explorer", "window_switch", {"event_hint": EventType.ACTIVE_WINDOW_CHANGED.value}),
        69: ("Alert Warning", "error_dialog", {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}),
        83: ("Save As Dialog", "confirm_dialog", {"popup_active": True, "popup_kind": "confirm", "event_hint": EventType.CONFIRMATION_DIALOG.value}),
        97: ("Google Chrome - Results", "nav", {"event_hint": EventType.PAGE_NAVIGATION.value}),
        111: ("Toast Popup", "popup", {"popup_active": True, "popup_kind": "generic", "event_hint": EventType.POPUP_APPEARED.value}),
    }
    important_frame_ids = {idx + 1 for idx in transient_indices}

    interval = 1.0 / capture_fps
    base_ts = 0.0
    for i in range(total_frames):
        window = "Google Chrome"
        meta: dict[str, Any] = {}
        fill = 100
        if i in transient_indices:
            window, kind, extra = transient_indices[i]
            meta.update(extra)
            meta["transient_id"] = f"tr_{i}"
            meta["transient_kind"] = kind
            fill = 210 if "dialog" in kind or "popup" in kind else 160
        elif i % 3 == 0:
            # Minor background animation / cursor jitter noise.
            fill = 102

        rgb = bytearray([fill] * (w * h * 3))
        if i % 3 == 0:
            rgb[0] = (i * 11) % 256
        thumb = make_grayscale_thumbnail_from_rgb(bytes(rgb), w, h, w, h)
        frames.append(
            ScreenFrame(
                frame_id=i + 1,
                timestamp=base_ts + i * interval,
                wall_time=time.time() + i * interval,
                width=w,
                height=h,
                image=bytes(rgb),
                active_window=window,
                backend="benchmark",
                thumbnail=thumb,
                thumb_width=w,
                thumb_height=h,
                metadata=meta,
            )
        )
    return frames, important_frame_ids


def _run_fifo(frames: list[ScreenFrame], important_ids: set[int], capture_fps: float, perception_fps: float) -> StrategyResult:
    tracemalloc.start()
    t0 = time.perf_counter()
    ratio = int(round(capture_fps / perception_fps))
    buf = FIFOFrameBuffer(max_size=0)  # unbounded FIFO
    ages: list[float] = []
    seen_important: set[int] = set()
    processed = 0

    for idx, frame in enumerate(frames):
        buf.push(frame)
        if (idx + 1) % ratio == 0:
            popped = buf.pop(timeout=0)
            if popped is not None:
                processed += 1
                ages.append(frame.timestamp - popped.timestamp)
                if popped.frame_id in important_ids:
                    seen_important.add(popped.frame_id)

    overhead_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    s = summarize_samples(ages)
    missed = len(important_ids) - len(seen_important)
    return StrategyResult(
        strategy="FIFO (Baseline A)",
        total_frames_captured=len(frames),
        total_frames_processed=processed,
        avg_frame_age_s=round(s["mean"], 4),
        p50_frame_age_s=round(s["p50"], 4),
        p95_frame_age_s=round(s["p95"], 4),
        max_frame_age_s=round(s["max"], 4),
        peak_queue_size=buf.peak_size,
        peak_mem_mb=round(peak_b / (1024 * 1024), 4),
        transient_events_injected=len(important_ids),
        transient_events_observed=len(seen_important),
        event_miss_rate=round(missed / max(1, len(important_ids)), 4),
        processing_overhead_ms=round(overhead_ms, 3),
    )


def _run_latest_only(frames: list[ScreenFrame], important_ids: set[int], capture_fps: float, perception_fps: float) -> StrategyResult:
    tracemalloc.start()
    t0 = time.perf_counter()
    ratio = int(round(capture_fps / perception_fps))
    buf = LatestFrameBuffer()
    ages: list[float] = []
    seen_important: set[int] = set()
    processed = 0

    for idx, frame in enumerate(frames):
        buf.push(frame)
        if (idx + 1) % ratio == 0:
            popped = buf.pop_latest(timeout=0)
            if popped is not None:
                processed += 1
                ages.append(frame.timestamp - popped.timestamp)
                if popped.frame_id in important_ids:
                    seen_important.add(popped.frame_id)

    overhead_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    s = summarize_samples(ages)
    missed = len(important_ids) - len(seen_important)
    return StrategyResult(
        strategy="Latest Frame (Baseline B)",
        total_frames_captured=len(frames),
        total_frames_processed=processed,
        avg_frame_age_s=round(s["mean"], 4),
        p50_frame_age_s=round(s["p50"], 4),
        p95_frame_age_s=round(s["p95"], 4),
        max_frame_age_s=round(s["max"], 4),
        peak_queue_size=1,
        peak_mem_mb=round(peak_b / (1024 * 1024), 4),
        transient_events_injected=len(important_ids),
        transient_events_observed=len(seen_important),
        event_miss_rate=round(missed / max(1, len(important_ids)), 4),
        processing_overhead_ms=round(overhead_ms, 3),
    )


def _run_hybrid(frames: list[ScreenFrame], important_ids: set[int], capture_fps: float, perception_fps: float) -> StrategyResult:
    tracemalloc.start()
    t0 = time.perf_counter()
    ratio = int(round(capture_fps / perception_fps))
    scheduler = AdaptiveEventScheduler(
        frame_buffer=LatestFrameBuffer(),
        selector=SmartFrameSelector(periodic_refresh_s=2.0),
        detector=EventDetector(default_ttl_s=10.0),
        event_queue=BoundedEventQueue(capacity=64, policy=EventPolicy()),
    )
    ages: list[float] = []
    seen_important: set[int] = set()
    processed = 0

    for idx, frame in enumerate(frames):
        scheduler.ingest_frame(frame)
        if (idx + 1) % ratio == 0:
            pkg = scheduler.next_package(timeout=0, now=frame.timestamp)
            if pkg is not None:
                processed += 1
                if pkg.latest_frame is not None:
                    ages.append(frame.timestamp - pkg.latest_frame.timestamp)
                    if pkg.latest_frame.frame_id in important_ids:
                        seen_important.add(pkg.latest_frame.frame_id)
                for ev in pkg.important_events:
                    if ev.frame_id in important_ids:
                        seen_important.add(ev.frame_id)

    overhead_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    s = summarize_samples(ages)
    missed = len(important_ids) - len(seen_important)
    return StrategyResult(
        strategy="Hybrid (Latest + Events)",
        total_frames_captured=len(frames),
        total_frames_processed=processed,
        avg_frame_age_s=round(s["mean"], 4),
        p50_frame_age_s=round(s["p50"], 4),
        p95_frame_age_s=round(s["p95"], 4),
        max_frame_age_s=round(s["max"], 4),
        peak_queue_size=scheduler.event_queue.peak_size,
        peak_mem_mb=round(peak_b / (1024 * 1024), 4),
        transient_events_injected=len(important_ids),
        transient_events_observed=len(seen_important),
        event_miss_rate=round(missed / max(1, len(important_ids)), 4),
        processing_overhead_ms=round(overhead_ms, 3),
    )


def run_frame_buffering_benchmark(
    total_frames: int = 120,
    capture_fps: float = 30.0,
    perception_fps: float = 2.0,
    save_json: str | None = None,
) -> dict[str, Any]:
    """Run all three buffering strategies on identical 30 FPS / 2 FPS workloads."""
    frames, important_ids = _build_scenario_frames(
        total_frames=total_frames,
        capture_fps=capture_fps,
    )
    results = [
        _run_fifo(frames, important_ids, capture_fps, perception_fps),
        _run_latest_only(frames, important_ids, capture_fps, perception_fps),
        _run_hybrid(frames, important_ids, capture_fps, perception_fps),
    ]
    report = {
        "config": {
            "total_frames": total_frames,
            "capture_fps": capture_fps,
            "perception_fps": perception_fps,
            "transient_events_injected": len(important_ids),
        },
        "results": [asdict(r) for r in results],
    }
    if save_json:
        out = Path(save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_benchmark_table(report: dict[str, Any]) -> str:
    """Render benchmark report as a clean markdown comparison table."""
    lines = [
        "| Strategy | Avg Age (s) | p95 Age (s) | Max Age (s) | Peak Q | Mem (MB) | Events Seen | Miss Rate | Overhead (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['strategy']} | {r['avg_frame_age_s']:.4f} | {r['p95_frame_age_s']:.4f} | "
            f"{r['max_frame_age_s']:.4f} | {r['peak_queue_size']} | {r['peak_mem_mb']:.4f} | "
            f"{r['transient_events_observed']}/{r['transient_events_injected']} | "
            f"{r['event_miss_rate'] * 100:.1f}% | {r['processing_overhead_ms']:.2f} |"
        )
    return "\n".join(lines)
