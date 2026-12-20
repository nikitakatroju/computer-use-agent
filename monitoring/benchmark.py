"""Reproducible benchmark suite separating discrete-event, wall-clock threaded, and behavioral runs.

Compares:
  A. Traditional FIFO frame processing (unbounded queue)
  B. Latest Frame Buffer (capacity-1 mailbox only)
  C. Latest Frame Buffer + Adaptive Event Scheduler (hybrid)

Fixes common synthetic-benchmark artifacts:
- Uses an independent asynchronous perception clock with deterministic non-zero phase jitter
  relative to the 30 FPS capture clock (eliminating artificial 0.0000 s frame-age readings).
- Includes a real wall-clock threaded producer/consumer benchmark alongside discrete-event runs.
- Computes percentiles over raw per-task latency samples rather than mean-of-means.
- Verifies actual task outcomes without hardcoded success counters.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import threading
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.orchestrator import ComputerUseAgent
from capture.audio import SyntheticAudioSource
from capture.frame_buffer import FIFOFrameBuffer, LatestFrameBuffer, ScreenFrame
from capture.screen import DEFAULT_THUMB_H, DEFAULT_THUMB_W, make_grayscale_thumbnail_from_rgb
from config.policies import EventType, RiskLevel
from execution.command_schema import StructuredCommand
from monitoring.metrics import summarize_samples
from perception.event_detector import EventDetector
from perception.frame_selector import SmartFrameSelector
from perception.vision import UIElement
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler


@dataclass
class StrategyResult:
    strategy: str
    mode: str  # discrete_event_async | realtime_threaded
    total_frames_captured: int
    total_frames_processed: int
    avg_frame_age_s: float
    p50_frame_age_s: float
    p95_frame_age_s: float
    max_frame_age_s: float
    peak_queue_size: int
    peak_traced_mem_mb: float
    wall_time_ms: float
    avg_ingest_us: float
    transient_events_injected: int
    transient_events_observed: int
    event_miss_rate: float


def _build_scenario_frames(
    total_frames: int = 180,
    capture_fps: float = 30.0,
    w: int = DEFAULT_THUMB_W,
    h: int = DEFAULT_THUMB_H,
) -> tuple[list[ScreenFrame], set[int]]:
    """Generate identical deterministic frames with transient popups/dialogs/window switches."""
    frames: list[ScreenFrame] = []
    # Short-lived 1-frame transient events injected between 2-FPS AI ticks.
    transient_specs: list[tuple[int, str, str, dict[str, Any]]] = [
        (4, "Error Dialog", "error_dialog", {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}),
        (21, "Confirm Delete", "confirm_dialog", {"popup_active": True, "popup_kind": "confirm", "event_hint": EventType.CONFIRMATION_DIALOG.value}),
        (37, "Notification Popup", "popup", {"popup_active": True, "popup_kind": "generic", "event_hint": EventType.POPUP_APPEARED.value}),
        (53, "File Explorer", "window_switch", {"event_hint": EventType.ACTIVE_WINDOW_CHANGED.value}),
        (69, "Alert Warning", "error_dialog", {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}),
        (83, "Save As Dialog", "confirm_dialog", {"popup_active": True, "popup_kind": "confirm", "event_hint": EventType.CONFIRMATION_DIALOG.value}),
        (97, "Google Chrome - Results", "nav", {"event_hint": EventType.PAGE_NAVIGATION.value}),
        (111, "Toast Popup", "popup", {"popup_active": True, "popup_kind": "generic", "event_hint": EventType.POPUP_APPEARED.value}),
        (127, "Permission Dialog", "confirm_dialog", {"popup_active": True, "popup_kind": "confirm", "event_hint": EventType.CONFIRMATION_DIALOG.value}),
        (142, "Download Complete", "popup", {"popup_active": True, "popup_kind": "generic", "event_hint": EventType.POPUP_APPEARED.value}),
        (158, "Network Error", "error_dialog", {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}),
        (172, "Settings Window", "window_switch", {"event_hint": EventType.ACTIVE_WINDOW_CHANGED.value}),
    ]
    transient_map = {idx: (win, kind, extra) for idx, win, kind, extra in transient_specs if idx < total_frames}
    important_frame_ids = {idx + 1 for idx in transient_map}

    interval = 1.0 / capture_fps
    for i in range(total_frames):
        window = "Google Chrome"
        meta: dict[str, Any] = {}
        fill = 100
        if i in transient_map:
            window, kind, extra = transient_map[i]
            meta.update(extra)
            meta["transient_id"] = f"tr_{i}"
            meta["transient_kind"] = kind
            fill = 215 if "dialog" in kind or "popup" in kind else 165
        elif i % 3 == 0:
            fill = 102

        rgb = bytearray([fill] * (w * h * 3))
        if i % 3 == 0:
            rgb[0] = (i * 11) % 256
        thumb = make_grayscale_thumbnail_from_rgb(bytes(rgb), w, h, w, h)
        frames.append(
            ScreenFrame(
                frame_id=i + 1,
                timestamp=i * interval,
                wall_time=time.time() + i * interval,
                width=w,
                height=h,
                image=bytes(rgb),
                active_window=window,
                backend="benchmark_synthetic",
                thumbnail=thumb,
                thumb_width=w,
                thumb_height=h,
                metadata=meta,
            )
        )
    return frames, important_frame_ids


def _build_perception_ticks(
    total_duration_s: float,
    capture_fps: float,
    perception_fps: float,
    seed: int = 42,
) -> list[float]:
    """Generate asynchronous consumer poll timestamps offset realistically between capture frames."""
    rng = random.Random(seed)
    period = 1.0 / perception_fps
    cap_period = 1.0 / capture_fps
    ticks: list[float] = []
    t = period
    while t <= total_duration_s + 1e-9:
        # Uniform phase arrival jitter within one capture frame period (reflects real async polling).
        jitter = rng.uniform(0.15 * cap_period, 0.95 * cap_period)
        ticks.append(min(total_duration_s + cap_period * 0.5, t + jitter))
        t += period
    return ticks


def _run_discrete_strategy(
    name: str,
    frames: list[ScreenFrame],
    ticks: list[float],
    important_ids: set[int],
) -> StrategyResult:
    tracemalloc.start()
    wall0 = time.perf_counter()

    fifo = FIFOFrameBuffer(max_size=0) if name == "fifo" else None
    latest = LatestFrameBuffer() if name == "latest" else None
    scheduler = (
        AdaptiveEventScheduler(
            frame_buffer=LatestFrameBuffer(),
            selector=SmartFrameSelector(periodic_refresh_s=2.0),
            detector=EventDetector(default_ttl_s=10.0),
            event_queue=BoundedEventQueue(capacity=64, policy=EventPolicy()),
        )
        if name == "hybrid"
        else None
    )

    ages: list[float] = []
    seen_important: set[int] = set()
    processed = 0
    f_idx = 0
    n_frames = len(frames)

    for tick_ts in ticks:
        # Ingest all capture frames that arrived on or before this perception tick.
        while f_idx < n_frames and frames[f_idx].timestamp <= tick_ts:
            fr = frames[f_idx]
            if fifo is not None:
                fifo.push(fr)
            elif latest is not None:
                latest.push(fr)
            elif scheduler is not None:
                scheduler.ingest_frame(fr)
            f_idx += 1

        if fifo is not None:
            popped = fifo.pop(timeout=0)
            if popped is not None:
                processed += 1
                ages.append(max(0.0, tick_ts - popped.timestamp))
                if popped.frame_id in important_ids:
                    seen_important.add(popped.frame_id)
        elif latest is not None:
            popped = latest.pop_latest(timeout=0)
            if popped is not None:
                processed += 1
                ages.append(max(0.0, tick_ts - popped.timestamp))
                if popped.frame_id in important_ids:
                    seen_important.add(popped.frame_id)
        elif scheduler is not None:
            pkg = scheduler.next_package(timeout=0, now=tick_ts)
            if pkg is not None:
                processed += 1
                if pkg.latest_frame is not None:
                    ages.append(max(0.0, tick_ts - pkg.latest_frame.timestamp))
                    if pkg.latest_frame.frame_id in important_ids:
                        seen_important.add(pkg.latest_frame.frame_id)
                for ev in pkg.important_events:
                    if ev.frame_id in important_ids:
                        seen_important.add(ev.frame_id)

    # Ingest any trailing frames after the last perception tick.
    while f_idx < n_frames:
        fr = frames[f_idx]
        if fifo is not None:
            fifo.push(fr)
        elif latest is not None:
            latest.push(fr)
        elif scheduler is not None:
            scheduler.ingest_frame(fr)
        f_idx += 1

    wall_ms = (time.perf_counter() - wall0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    s = summarize_samples(ages)
    missed = len(important_ids) - len(seen_important)
    label = {
        "fifo": "FIFO (Baseline A)",
        "latest": "Latest Frame (Baseline B)",
        "hybrid": "Hybrid (Latest + Events)",
    }[name]
    peak_q = (
        fifo.peak_size if fifo is not None else 1 if latest is not None else scheduler.event_queue.peak_size  # type: ignore[union-attr]
    )
    return StrategyResult(
        strategy=label,
        mode="discrete_event_async",
        total_frames_captured=n_frames,
        total_frames_processed=processed,
        avg_frame_age_s=round(s["mean"], 4),
        p50_frame_age_s=round(s["p50"], 4),
        p95_frame_age_s=round(s["p95"], 4),
        max_frame_age_s=round(s["max"], 4),
        peak_queue_size=peak_q,
        peak_traced_mem_mb=round(peak_b / (1024 * 1024), 4),
        wall_time_ms=round(wall_ms, 3),
        avg_ingest_us=round((wall_ms * 1000.0) / max(1, n_frames), 2),
        transient_events_injected=len(important_ids),
        transient_events_observed=len(seen_important),
        event_miss_rate=round(missed / max(1, len(important_ids)), 4),
    )


def run_frame_buffering_benchmark(
    total_frames: int = 180,
    capture_fps: float = 30.0,
    perception_fps: float = 2.0,
    save_json: str | None = None,
) -> dict[str, Any]:
    """Run all three buffering strategies under identical asynchronous 30 FPS / 2 FPS schedules."""
    frames, important_ids = _build_scenario_frames(
        total_frames=total_frames,
        capture_fps=capture_fps,
    )
    duration_s = total_frames / capture_fps
    ticks = _build_perception_ticks(duration_s, capture_fps, perception_fps, seed=42)

    results = [
        _run_discrete_strategy("fifo", frames, ticks, important_ids),
        _run_discrete_strategy("latest", frames, ticks, important_ids),
        _run_discrete_strategy("hybrid", frames, ticks, important_ids),
    ]
    report = {
        "mode": "discrete_event_async",
        "config": {
            "total_frames": total_frames,
            "capture_fps": capture_fps,
            "perception_fps": perception_fps,
            "perception_ticks": len(ticks),
            "transient_events_injected": len(important_ids),
        },
        "results": [asdict(r) for r in results],
    }
    if save_json:
        out = Path(save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_realtime_threaded_benchmark(
    duration_s: float = 1.5,
    capture_fps: float = 30.0,
    perception_fps: float = 2.0,
) -> dict[str, Any]:
    """Run real wall-clock producer (30 FPS thread) vs consumer (2 FPS thread) across all 3 strategies."""
    results: list[StrategyResult] = []
    cap_interval = 1.0 / capture_fps
    perc_interval = 1.0 / perception_fps
    w, h = DEFAULT_THUMB_W, DEFAULT_THUMB_H
    transient_frames = {5, 22, 38}

    for name, label in [
        ("fifo", "FIFO (Baseline A)"),
        ("latest", "Latest Frame (Baseline B)"),
        ("hybrid", "Hybrid (Latest + Events)"),
    ]:
        fifo = FIFOFrameBuffer(max_size=0) if name == "fifo" else None
        latest = LatestFrameBuffer() if name == "latest" else None
        sched = AdaptiveEventScheduler() if name == "hybrid" else None
        stop_ev = threading.Event()
        ages: list[float] = []
        seen_imp: set[int] = set()
        injected: set[int] = set()
        captured_count = 0
        processed_count = 0

        def producer() -> None:
            nonlocal captured_count
            idx = 0
            next_t = time.perf_counter()
            while not stop_ev.is_set():
                idx += 1
                is_tr = idx in transient_frames
                fill = 220 if is_tr else 100
                win = f"Popup {idx}" if is_tr else "Google Chrome"
                meta = (
                    {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}
                    if is_tr
                    else {}
                )
                rgb = bytes([fill] * (w * h * 3))
                fr = ScreenFrame(
                    frame_id=idx,
                    timestamp=time.perf_counter(),
                    wall_time=time.time(),
                    width=w,
                    height=h,
                    image=rgb,
                    active_window=win,
                    backend="realtime_threaded",
                    thumbnail=make_grayscale_thumbnail_from_rgb(rgb, w, h, w, h),
                    thumb_width=w,
                    thumb_height=h,
                    metadata=meta,
                )
                if is_tr:
                    injected.add(idx)
                captured_count += 1
                if fifo is not None:
                    fifo.push(fr)
                elif latest is not None:
                    latest.push(fr)
                elif sched is not None:
                    sched.ingest_frame(fr)
                next_t += cap_interval
                rem = next_t - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)

        t0 = time.perf_counter()
        prod_thread = threading.Thread(target=producer, daemon=True)
        prod_thread.start()
        end_at = t0 + duration_s
        next_poll = t0 + perc_interval
        while time.perf_counter() < end_at:
            rem = next_poll - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            now = time.perf_counter()
            next_poll += perc_interval
            if fifo is not None:
                p = fifo.pop(timeout=0)
                if p is not None:
                    processed_count += 1
                    ages.append(max(0.0, now - p.timestamp))
                    if p.frame_id in injected:
                        seen_imp.add(p.frame_id)
            elif latest is not None:
                p = latest.pop_latest(timeout=0)
                if p is not None:
                    processed_count += 1
                    ages.append(max(0.0, now - p.timestamp))
                    if p.frame_id in injected:
                        seen_imp.add(p.frame_id)
            elif sched is not None:
                pkg = sched.next_package(timeout=0, now=now)
                if pkg is not None:
                    processed_count += 1
                    if pkg.latest_frame is not None:
                        ages.append(max(0.0, now - pkg.latest_frame.timestamp))
                        if pkg.latest_frame.frame_id in injected:
                            seen_imp.add(pkg.latest_frame.frame_id)
                    for ev in pkg.important_events:
                        if ev.frame_id in injected:
                            seen_imp.add(ev.frame_id)

        stop_ev.set()
        prod_thread.join(timeout=1.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        s = summarize_samples(ages)
        peak_q = fifo.peak_size if fifo is not None else 1 if latest is not None else sched.event_queue.peak_size  # type: ignore[union-attr]
        missed = len(injected) - len(seen_imp)
        results.append(
            StrategyResult(
                strategy=label,
                mode="realtime_threaded",
                total_frames_captured=captured_count,
                total_frames_processed=processed_count,
                avg_frame_age_s=round(s["mean"], 4),
                p50_frame_age_s=round(s["p50"], 4),
                p95_frame_age_s=round(s["p95"], 4),
                max_frame_age_s=round(s["max"], 4),
                peak_queue_size=peak_q,
                peak_traced_mem_mb=0.0,
                wall_time_ms=round(wall_ms, 2),
                avg_ingest_us=0.0,
                transient_events_injected=len(injected),
                transient_events_observed=len(seen_imp),
                event_miss_rate=round(missed / max(1, len(injected)), 4),
            )
        )

    return {
        "mode": "realtime_threaded",
        "config": {"duration_s": duration_s, "capture_fps": capture_fps, "perception_fps": perception_fps},
        "results": [asdict(r) for r in results],
    }


def run_behavioral_benchmarks(trials: int = 10) -> dict[str, Any]:
    """Measure raw-sample latencies, interruption, stale-target rejection, model calls & recovery."""
    speech_to_action_ms: list[float] = []
    inst_to_action_ms: list[float] = []
    task_completion_ms: list[float] = []
    interruption_ms: list[float] = []
    obsolete_executed = 0
    stale_targets_rejected = 0
    stale_targets_tested = 0
    tasks_total = 0
    tasks_ok = 0
    model_calls_total = 0
    fast_path_total = 0
    recoveries_attempted = 0
    recoveries_ok = 0

    for t in range(trials):
        agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
        frame = agent.screen_capture.capture_once()
        frame.active_window = "Google Chrome - Search"
        frame.metadata["elements"] = [
            UIElement("txt_1", "textbox", "Search", (100, 100, 400, 140), "dom", 0.99, focused=True),
            UIElement("link_1", "link", "Result One", (100, 180, 420, 210), "dom", 0.98),
            UIElement("link_2", "link", "Result Two", (100, 230, 420, 260), "dom", 0.98),
            UIElement("btn_dl", "button", "Download PDF", (500, 180, 620, 220), "dom", 0.97),
        ]
        agent.memory.update(agent.ui_detector.inspect(frame, state_version=1))

        def _advance_obs(win_name: str, keep_elements: bool = False):
            step_counter = {"n": 0}

            def _obs():
                step_counter["n"] += 1
                f = agent.screen_capture.capture_once()
                f.active_window = f"{win_name} (step {step_counter['n']})"
                if keep_elements:
                    f.metadata["elements"] = [
                        UIElement("txt_1", "textbox", "Search", (100, 100, 400, 140), "dom", 0.99, focused=True),
                    ]
                return agent.memory.update(agent.ui_detector.inspect(f, state_version=agent.memory.get_state().state_version))
            return _obs

        # 1. Audio-driven task: verify actual returned status instead of assuming success.
        audio_src = SyntheticAudioSource()
        agent.asr.queue_utterance("Open Chrome")  # type: ignore[attr-defined]
        audio_results: list[dict[str, Any]] = []
        audio_obs = _advance_obs("Google Chrome - Opened", keep_elements=True)
        audio_results.extend(agent.ingest_audio_chunk(audio_src.make_speech_tone(timestamp=time.perf_counter()), post_action_observer=audio_obs))
        for _ in range(12):
            audio_results.extend(agent.ingest_audio_chunk(audio_src.make_silence(timestamp=time.perf_counter()), post_action_observer=audio_obs))
        tasks_total += 1
        if any(r.get("status") == "completed" for r in audio_results):
            tasks_ok += 1

        # Re-seed search results page before ordinal & search tests.
        f_seed = agent.screen_capture.capture_once()
        f_seed.active_window = "Google Chrome - Search"
        f_seed.metadata["elements"] = [
            UIElement("txt_1", "textbox", "Search", (100, 100, 400, 140), "dom", 0.99, focused=True),
            UIElement("link_1", "link", "Result One", (100, 180, 420, 210), "dom", 0.98),
            UIElement("link_2", "link", "Result Two", (100, 230, 420, 260), "dom", 0.98),
        ]
        agent.memory.update(agent.ui_detector.inspect(f_seed, state_version=agent.memory.get_state().state_version))

        # 2. Fast-path ordinal + complex AI multi-step task + folder + scroll.
        for phrase, next_win, keep_el in [
            ("Open the second result", "Result Two - Chrome", True),
            ("Open Chrome and search for ML internships", "Google Search - ML internships", True),
            ("Create a folder named Research", "File Explorer - Research", False),
            ("Scroll down", "File Explorer - Research Scrolled", False),
        ]:
            res = agent.submit_transcript(phrase, is_final=True, post_action_observer=_advance_obs(next_win, keep_elements=keep_el))
            tasks_total += 1
            if res["status"] == "completed":
                tasks_ok += 1

        # 3. Interruption benchmark: partial -> replacement -> verify obsolete command rejected.
        p1 = agent.submit_transcript("Open Chrome and search for Python", is_final=False)
        old_id, old_v = p1["instruction_id"], p1["version"]
        t_int0 = time.perf_counter()
        agent.submit_transcript(
            "Actually, open the previous page instead.",
            is_final=True,
            instruction_id=agent.asr.next_instruction_id(),  # type: ignore[attr-defined]
            post_action_observer=_advance_obs("Previous Page"),
        )
        interruption_ms.append((time.perf_counter() - t_int0) * 1000.0)
        obsolete_cmd = StructuredCommand.from_dict(
            {
                "command_id": f"cmd_obs_{t}",
                "instruction_id": old_id,
                "instruction_version": old_v,
                "action": "open_app",
                "target": {},
                "parameters": {"app": "chrome"},
                "expected_result": "must not execute",
                "state_version": agent.memory.get_state().state_version,
                "risk_level": RiskLevel.LOW.value,
            }
        )
        obs_res = agent.executor.execute(obsolete_cmd, authorized=True)
        if obs_res.status != "rejected":
            obsolete_executed += 1

        # 4. Stale-target benchmark: mutate state version / window before clicking.
        stale_targets_tested += 1
        cur = agent.instruction_manager.get_current()
        assert cur is not None
        stale_cmd = StructuredCommand.from_dict(
            {
                "command_id": f"cmd_stale_{t}",
                "instruction_id": cur.instruction_id,
                "instruction_version": cur.version,
                "action": "click",
                "target": {"role": "button", "name": "Disappeared Button"},
                "parameters": {},
                "expected_result": "must reject",
                "state_version": 0,
                "risk_level": RiskLevel.LOW.value,
                "expected_window": "Old Window",
            }
        )
        stale_res = agent.executor.execute(stale_cmd, authorized=True)
        if stale_res.status == "rejected":
            stale_targets_rejected += 1

        # 5. Recovery benchmark: first observation unchanged, second observation succeeds.
        obs_calls = {"n": 0}

        def _flaky_observer():
            obs_calls["n"] += 1
            if obs_calls["n"] == 1:
                return agent.memory.get_state()
            f = agent.screen_capture.capture_once()
            f.active_window = f"Recovered Window {t}"
            return agent.memory.update(agent.ui_detector.inspect(f, state_version=agent.memory.get_state().state_version))

        agent.submit_transcript("Scroll up", is_final=True, post_action_observer=_flaky_observer)

        # Collect RAW per-task samples (not mean-of-means) for accurate p50/p95/p99!
        speech_to_action_ms.extend(v * 1000.0 for v in agent.metrics.raw_timings("speech_to_action_latency_s"))
        inst_to_action_ms.extend(v * 1000.0 for v in agent.metrics.raw_timings("instruction_to_action_latency_s"))
        task_completion_ms.extend(v * 1000.0 for v in agent.metrics.raw_timings("task_completion_latency_s"))

        model_calls_total += agent.reasoning_engine.total_model_calls
        fast_path_total += agent.reasoning_engine.total_fast_path_calls
        recoveries_attempted += agent.verifier.total_recoveries_attempted
        recoveries_ok += agent.verifier.total_recoveries_succeeded
        agent.close()

    return {
        "mode": "offline_mock_behavioral",
        "trials": trials,
        "speech_to_action_ms": summarize_samples(speech_to_action_ms),
        "instruction_to_first_action_ms": summarize_samples(inst_to_action_ms),
        "task_completion_ms": summarize_samples(task_completion_ms),
        "interruption_response_ms": summarize_samples(interruption_ms),
        "obsolete_commands_executed": obsolete_executed,
        "stale_target_rejection_rate": round(stale_targets_rejected / max(1, stale_targets_tested), 4),
        "model_calls_total": model_calls_total,
        "fast_path_calls_total": fast_path_total,
        "avg_model_calls_per_task": round(model_calls_total / max(1, tasks_total), 3),
        "tasks_total": tasks_total,
        "tasks_succeeded": tasks_ok,
        "task_success_rate": round(tasks_ok / max(1, tasks_total), 4),
        "recovery_attempts": recoveries_attempted,
        "recovery_success_rate": round(recoveries_ok / max(1, recoveries_attempted), 4),
    }


def collect_environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count() or 0,
    }
    try:
        import psutil  # type: ignore[import-not-found]

        info["ram_total_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        info["ram_total_gb"] = None
    return info


def run_full_benchmark_suite(
    total_frames: int = 180,
    capture_fps: float = 30.0,
    perception_fps: float = 2.0,
    behavioral_trials: int = 10,
    include_realtime_threaded: bool = False,
    save_json: str | None = None,
) -> dict[str, Any]:
    """Run discrete-event buffering, optional wall-clock threaded, and behavioral benchmarks."""
    fb = run_frame_buffering_benchmark(
        total_frames=total_frames,
        capture_fps=capture_fps,
        perception_fps=perception_fps,
    )
    beh = run_behavioral_benchmarks(trials=behavioral_trials)
    report: dict[str, Any] = {
        "environment": collect_environment_info(),
        "frame_buffering": fb,
        "behavioral": beh,
    }
    if include_realtime_threaded:
        report["realtime_threaded"] = run_realtime_threaded_benchmark(
            duration_s=1.5,
            capture_fps=capture_fps,
            perception_fps=perception_fps,
        )
    if save_json:
        out = Path(save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_benchmark_table(report: dict[str, Any]) -> str:
    """Render frame buffering benchmark report as a clean markdown comparison table."""
    lines = [
        "| Strategy | Avg Age (s) | p50 Age (s) | p95 Age (s) | Max Age (s) | Peak Q | Traced Mem (MB) | Avg Ingest (us) | Events Seen | Miss Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['strategy']} | {r['avg_frame_age_s']:.4f} | {r['p50_frame_age_s']:.4f} | "
            f"{r['p95_frame_age_s']:.4f} | {r['max_frame_age_s']:.4f} | {r['peak_queue_size']} | "
            f"{r['peak_traced_mem_mb']:.4f} | {r['avg_ingest_us']:.1f} | "
            f"{r['transient_events_observed']}/{r['transient_events_injected']} | "
            f"{r['event_miss_rate'] * 100:.1f}% |"
        )
    return "\n".join(lines)
