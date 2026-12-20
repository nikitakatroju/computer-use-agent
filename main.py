"""CLI entrypoint for Computer-Use AI Agent: UI console, interactive CLI, capture, demo, benchmarks."""

from __future__ import annotations

import argparse
import json
import time

from agent.orchestrator import ComputerUseAgent
from capture.screen import ScreenCapture
from config.settings import load_settings
from monitoring.benchmark import (
    format_benchmark_table,
    run_full_benchmark_suite,
)
from monitoring.logger import setup_logging
from monitoring.metrics import MetricsCollector
from perception.event_detector import EventDetector
from perception.frame_selector import SmartFrameSelector
from perception.vision import UIElement
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler
from ui.web_console import AgentWebConsole


def run_phase1_capture(duration_s: float, backend: str, target_fps: float, perception_fps: float) -> None:
    """Run live Phase 1 screen capture + LatestFrameBuffer + AdaptiveEventScheduler."""
    settings = load_settings()
    logger = setup_logging(settings.log_level, settings.log_file)
    metrics = MetricsCollector()

    scheduler = AdaptiveEventScheduler(
        selector=SmartFrameSelector(
            pixel_diff_threshold=settings.capture.pixel_diff_threshold,
            periodic_refresh_s=settings.capture.periodic_refresh_s,
        ),
        detector=EventDetector(
            major_change_threshold=settings.capture.major_change_threshold,
            default_ttl_s=settings.scheduler.default_event_ttl_s,
        ),
        event_queue=BoundedEventQueue(
            capacity=settings.scheduler.event_queue_capacity,
            policy=EventPolicy(
                aging_boost_per_second=settings.scheduler.aging_boost_per_second,
                deadline_urgency_window_s=settings.scheduler.deadline_urgency_window_s,
                coalesce_window_s=settings.scheduler.coalesce_window_s,
            ),
        ),
    )
    capture = ScreenCapture(target_fps=target_fps, backend=backend)

    def _on_frame(frame) -> None:
        overwrote, events = scheduler.ingest_frame(frame)
        metrics.inc("frames_captured")
        if overwrote:
            metrics.inc("frames_overwritten")
        metrics.inc("events_detected", len(events))

    capture.start_background(on_frame=_on_frame)
    interval = 1.0 / max(0.5, perception_fps)
    end_at = time.perf_counter() + duration_s
    try:
        while time.perf_counter() < end_at:
            time.sleep(interval)
            pkg = scheduler.next_package(timeout=0)
            if pkg is not None:
                metrics.inc("packages_processed")
                if pkg.latest_frame is not None:
                    metrics.observe("frame_age_s", pkg.latest_frame.age())
    finally:
        capture.stop()

    report = {
        "backend": capture.backend.name,
        "capture_fps_measured": round(capture.measured_fps, 2),
        "scheduler": scheduler.stats(),
        "metrics": metrics.snapshot(),
    }
    logger.info("Phase 1 capture summary:\n%s", json.dumps(report, indent=2))


def run_end_to_end_demo() -> None:
    """Demonstrate all 13 subsystems cooperating via ComputerUseAgent in offline dry-run mode."""
    logger = setup_logging("INFO")
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)

    # Seed realistic screen context with Chrome + search box + results.
    frame = agent.screen_capture.capture_once()
    frame.active_window = "Google Chrome - Search Results"
    frame.metadata["elements"] = [
        UIElement("txt_search", "textbox", "Search", (120, 80, 520, 120), "dom", 0.99, focused=True),
        UIElement("res_1", "link", "ML Internship Guide", (120, 180, 620, 210), "dom", 0.98),
        UIElement("res_2", "link", "Summer Machine Learning Internships 2026", (120, 240, 640, 270), "dom", 0.98),
        UIElement("btn_dl", "button", "Download PDF", (700, 180, 820, 220), "dom", 0.97),
    ]
    agent.memory.update(agent.ui_detector.inspect(frame, state_version=1))

    def _sim_state_advance(next_window: str):
        def _observe():
            f = agent.screen_capture.capture_once()
            f.active_window = next_window
            return agent.memory.update(agent.ui_detector.inspect(f, state_version=agent.memory.get_state().state_version))
        return _observe

    # 1. Partial speech -> predictive preparation ONLY (must NOT execute).
    r1 = agent.submit_transcript("Open Chrome and search for Python", is_final=False)
    logger.info("1) Partial speech -> status=%s", r1["status"])

    # 2. Mid-sentence interruption & replacement -> v1 superseded!
    r2 = agent.submit_transcript(
        "Actually, open the second result instead.",
        is_final=True,
        instruction_id=agent.asr.next_instruction_id(),  # type: ignore[attr-defined]
        post_action_observer=_sim_state_advance("Summer ML Internships - Google Chrome"),
    )
    logger.info("2) Interruption replace -> status=%s path=%s", r2["status"], r2.get("path_used"))

    # 3. Create folder -> deterministic fast path.
    r3 = agent.submit_transcript(
        "Create a folder named Research",
        is_final=True,
        post_action_observer=_sim_state_advance("File Explorer - Research"),
    )
    logger.info("3) Create folder -> status=%s path=%s", r3["status"], r3.get("path_used"))

    # 4. High-risk command -> safety confirmation gate blocks execution until explicitly approved.
    r4 = agent.submit_transcript("Delete important_report.pdf", is_final=True)
    logger.info("4) Delete file safety gate -> status=%s pending=%d", r4["status"], len(agent.safety_manager.list_pending_confirmations()))

    # 5. Reject the destructive command via interactive safety queue.
    pending = agent.safety_manager.list_pending_confirmations()
    if pending:
        rej = agent.reject_confirmation(pending[0].command.command_id)
        logger.info("5) User rejected destructive action -> %s", rej)

    snap = agent.get_state_snapshot()
    logger.info("Demo metrics summary: %s", json.dumps(snap["metrics"], indent=2))
    agent.close()


def run_interactive_cli(backend: str, dry_run: bool) -> None:
    """Practical terminal control interface for starting, speaking, interrupting, and confirming."""
    agent = ComputerUseAgent(capture_backend=backend, dry_run=dry_run)
    print("Computer-Use AI Agent Interactive CLI")
    print("Commands: start | stop | mic on|off | say <text> | partial <text> | interrupt | approve <id> | reject <id> | status | quit")
    try:
        while True:
            raw = input("agent> ").strip()
            if not raw:
                continue
            if raw in {"quit", "exit"}:
                break
            if raw == "start":
                agent.start()
                print("Agent started.")
            elif raw == "stop":
                agent.stop()
                print("Agent stopped.")
            elif raw.startswith("mic "):
                enable = raw.split(" ", 1)[1].strip().lower() in {"on", "true", "1"}
                print(json.dumps(agent.toggle_microphone(enable), indent=2))
            elif raw.startswith("partial "):
                print(json.dumps(agent.submit_transcript(raw[8:], is_final=False), indent=2))
            elif raw.startswith("say "):
                print(json.dumps(agent.submit_transcript(raw[4:], is_final=True), indent=2))
            elif raw == "interrupt":
                print(json.dumps(agent.interrupt(), indent=2))
            elif raw.startswith("approve "):
                print(json.dumps(agent.approve_confirmation(raw.split(" ", 1)[1].strip()), indent=2))
            elif raw.startswith("reject "):
                print(json.dumps(agent.reject_confirmation(raw.split(" ", 1)[1].strip()), indent=2))
            elif raw == "status":
                print(json.dumps(agent.get_state_snapshot(), indent=2))
            else:
                print(json.dumps(agent.submit_transcript(raw, is_final=True), indent=2))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        agent.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-Time Voice-Driven Computer-Use AI Agent")
    sub = ap.add_subparsers(dest="command", required=True)

    ui_p = sub.add_parser("ui", help="Launch local web control console")
    ui_p.add_argument("--host", default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8765)
    ui_p.add_argument("--backend", default="auto", choices=["auto", "mss", "win32", "synthetic"])
    ui_p.add_argument("--live-exec", action="store_true", help="Disable dry-run mode (use with caution)")
    ui_p.add_argument("--allow-remote", action="store_true", help="Permit binding to non-loopback host (token auth still enforced)")

    cli_p = sub.add_parser("interactive", help="Launch interactive terminal control CLI")
    cli_p.add_argument("--backend", default="auto", choices=["auto", "mss", "win32", "synthetic"])
    cli_p.add_argument("--live-exec", action="store_true")

    cap = sub.add_parser("capture", help="Run Phase 1 real-time screen capture loop")
    cap.add_argument("--duration", type=float, default=3.0)
    cap.add_argument("--backend", default="auto", choices=["auto", "mss", "win32", "synthetic"])
    cap.add_argument("--target-fps", type=float, default=30.0)
    cap.add_argument("--perception-fps", type=float, default=2.0)

    sub.add_parser("demo", help="Run offline end-to-end 13-subsystem walkthrough")

    bench = sub.add_parser("benchmark", help="Run full comparative benchmark suite")
    bench.add_argument("--frames", type=int, default=180)
    bench.add_argument("--capture-fps", type=float, default=30.0)
    bench.add_argument("--perception-fps", type=float, default=2.0)
    bench.add_argument("--realtime", action="store_true", help="Include real wall-clock threaded benchmark")
    bench.add_argument("--save-json", default="benchmark_results/latest.json")

    args = ap.parse_args()
    if args.command == "ui":
        agent = ComputerUseAgent(capture_backend=args.backend, dry_run=not args.live_exec)
        console = AgentWebConsole(agent, host=args.host, port=args.port, allow_remote=args.allow_remote)
        try:
            console.serve_forever()
        finally:
            agent.close()
    elif args.command == "interactive":
        run_interactive_cli(args.backend, dry_run=not args.live_exec)
    elif args.command == "capture":
        run_phase1_capture(args.duration, args.backend, args.target_fps, args.perception_fps)
    elif args.command == "demo":
        run_end_to_end_demo()
    elif args.command == "benchmark":
        report = run_full_benchmark_suite(
            total_frames=args.frames,
            capture_fps=args.capture_fps,
            perception_fps=args.perception_fps,
            include_realtime_threaded=args.realtime,
            save_json=args.save_json,
        )
        print("## Discrete-Event Async Benchmark")
        print(format_benchmark_table(report["frame_buffering"]))
        if "realtime_threaded" in report:
            print("\n## Real Wall-Clock Threaded Benchmark")
            print(format_benchmark_table(report["realtime_threaded"]))
        print("\n## Behavioral & End-to-End Metrics (Offline Mock)")
        print(json.dumps(report["behavioral"], indent=2))


if __name__ == "__main__":
    main()
