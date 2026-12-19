"""CLI entrypoint for running Phase 1 capture, end-to-end demo, or benchmarks."""

from __future__ import annotations

import argparse
import json
import time

from capture.screen import ScreenCapture
from config.settings import load_settings
from execution.command_parser import StreamingCommandParser
from execution.controller import SingleActionExecutor
from execution.recovery import ClosedLoopVerifier
from execution.safety_manager import ActionSafetyManager
from execution.validator import CommandValidator
from intelligence.confidence import ConfidenceManager
from intelligence.context_manager import ContextConsistencyManager
from intelligence.instruction_manager import InstructionManager, InstructionStatus
from intelligence.intent import IntentExtractor
from intelligence.predictor import PredictivePreparer
from intelligence.semantic_memory import SemanticEnvironmentMemory
from monitoring.benchmark import format_benchmark_table, run_frame_buffering_benchmark
from monitoring.logger import setup_logging
from monitoring.metrics import MetricsCollector
from perception.event_detector import EventDetector
from perception.frame_selector import SmartFrameSelector
from perception.ui_detector import UnifiedUIDetector
from perception.vision import UIElement
from reasoning.planner import HybridReasoningEngine
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler
from storage.database import SQLiteDatabase
from storage.memory_repository import MemoryRepository
from voice.speech_recognition import MockStreamingASR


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

    snap = metrics.snapshot()
    report = {
        "backend": capture.backend.name,
        "capture_fps_measured": round(capture.measured_fps, 2),
        "scheduler": scheduler.stats(),
        "metrics": snap,
    }
    logger.info("Phase 1 capture summary:\n%s", json.dumps(report, indent=2))


def run_end_to_end_demo() -> None:
    """Demonstrate all 13 subsystems cooperating safely in offline dry-run mode."""
    logger = setup_logging("INFO")
    db = SQLiteDatabase(":memory:")
    memory = SemanticEnvironmentMemory(repository=MemoryRepository(db))
    detector = UnifiedUIDetector()
    asr = MockStreamingASR()
    inst_mgr = InstructionManager()
    intent_ext = IntentExtractor()
    ctx_mgr = ContextConsistencyManager(memory)
    conf_mgr = ConfidenceManager()
    preparer = PredictivePreparer()
    engine = HybridReasoningEngine()
    parser = StreamingCommandParser()
    validator = CommandValidator(inst_mgr, memory)
    safety = ActionSafetyManager(require_confirmation_high_risk=True)
    executor = SingleActionExecutor(validator, safety, memory, dry_run=True)
    verifier = ClosedLoopVerifier()

    # Seed initial synthetic screen state with Chrome + Search button.
    capture = ScreenCapture(target_fps=30.0, backend="synthetic")
    frame = capture.capture_once()
    frame.active_window = "Google Chrome - New Tab"
    frame.metadata["elements"] = [
        UIElement("btn_1", "button", "Search", (400, 200, 520, 240), "dom", 0.99),
        UIElement("txt_1", "textbox", "Search", (120, 200, 390, 240), "dom", 0.99, focused=True),
    ]
    perception = detector.inspect(frame, state_version=1)
    memory.update(perception)

    # 1. Partial speech -> prediction prepared (NOT executed).
    seg_partial = asr.emit_transcript("Open Chrome and search for Python", is_final=False)
    rec1, sig1 = inst_mgr.ingest_transcript(seg_partial)
    logger.info("Speech [partial] %s (%s, v%d)", rec1.text, sig1, rec1.version)
    preparer.predict(rec1.instruction_id, rec1.version, [{"action": "open_app"}])
    preparer.mark_prepared(rec1.instruction_id)

    # 2. User interrupts & replaces instruction -> v1 superseded!
    seg_replace = asr.emit_transcript("Actually, open YouTube instead.", is_final=True, instruction_id=asr.next_instruction_id())
    rec2, sig2 = inst_mgr.ingest_transcript(seg_replace)
    rec1_after = inst_mgr.get(rec1.instruction_id)
    logger.info(
        "Speech [replace] %s (%s, v%d) | previous status=%s",
        rec2.text,
        sig2,
        rec2.version,
        rec1_after.status.value if rec1_after else "none",
    )
    preparer.discard(rec1.instruction_id)

    # 3. Intent -> Context -> Confidence -> Hybrid Reasoning -> Parser -> Safety -> Executor -> Verify.
    intent = intent_ext.extract(rec2.text)
    bound = ctx_mgr.bind(rec2.instruction_id, intent, speech_timestamp=seg_replace.timestamp)
    assessment = conf_mgr.assess(bound, requires_target=bool(intent.target_hint))
    inst_mgr.transition(rec2.instruction_id, InstructionStatus.AUTHORIZED)
    plan = engine.plan(rec2.instruction_id, rec2.version, intent, bound)
    commands = parser.parse_payload(plan.raw_json_commands)
    before = memory.get_state()
    result = executor.execute(commands[0], authorized=True)
    # Simulate page navigation for verification.
    frame2 = capture.capture_once()
    frame2.active_window = "YouTube - Google Chrome"
    memory.update(detector.inspect(frame2, state_version=2))
    verification = verifier.verify(commands[0], result, before, memory.get_state())
    logger.info(
        "Path=%s | Confidence=%s | Exec=%s (%s) | Verified=%s (%s)",
        plan.path_used,
        assessment.decision.value,
        result.status,
        result.reason,
        verification.verified,
        verification.reason,
    )

    # 4. High-risk command triggers safety confirmation gate.
    seg_del = asr.emit_transcript("Delete important_report.pdf", is_final=True)
    rec3, _ = inst_mgr.ingest_transcript(seg_del)
    inst_mgr.transition(rec3.instruction_id, InstructionStatus.AUTHORIZED)
    del_intent = intent_ext.extract(rec3.text)
    del_bound = ctx_mgr.bind(rec3.instruction_id, del_intent)
    del_plan = engine.plan(rec3.instruction_id, rec3.version, del_intent, del_bound)
    del_cmd = parser.parse_payload(del_plan.raw_json_commands)[0]
    del_res = executor.execute(del_cmd, authorized=True)
    logger.info("Safety gate check [delete_file]: status=%s reason=%s", del_res.status, del_res.reason)
    db.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-Time Voice-Driven Computer-Use AI Agent")
    sub = ap.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Run Phase 1 real-time screen capture loop")
    cap.add_argument("--duration", type=float, default=3.0)
    cap.add_argument("--backend", default="auto", choices=["auto", "mss", "win32", "synthetic"])
    cap.add_argument("--target-fps", type=float, default=30.0)
    cap.add_argument("--perception-fps", type=float, default=2.0)

    sub.add_parser("demo", help="Run offline end-to-end 13-subsystem walkthrough")

    bench = sub.add_parser("benchmark", help="Run FIFO vs Latest-Frame vs Hybrid benchmark")
    bench.add_argument("--frames", type=int, default=120)
    bench.add_argument("--capture-fps", type=float, default=30.0)
    bench.add_argument("--perception-fps", type=float, default=2.0)
    bench.add_argument("--save-json", default="benchmark_results/latest.json")

    args = ap.parse_args()
    if args.command == "capture":
        run_phase1_capture(args.duration, args.backend, args.target_fps, args.perception_fps)
    elif args.command == "demo":
        run_end_to_end_demo()
    elif args.command == "benchmark":
        report = run_frame_buffering_benchmark(
            total_frames=args.frames,
            capture_fps=args.capture_fps,
            perception_fps=args.perception_fps,
            save_json=args.save_json,
        )
        print(format_benchmark_table(report))


if __name__ == "__main__":
    main()
