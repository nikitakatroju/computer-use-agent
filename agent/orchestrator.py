"""Unified real-time orchestrator connecting all 13 subsystems with thread-safe lifecycle."""

from __future__ import annotations

import collections
import threading
import time
from typing import Any, Callable

from capture.audio import AudioCapture, AudioChunk
from capture.frame_buffer import LatestFrameBuffer, SnapshotRingBuffer
from capture.screen import ScreenCapture, ScreenCaptureBackend
from config.settings import Settings, load_settings
from execution.command_parser import StreamingCommandParser
from execution.command_schema import PYDANTIC_ACTIVE, StructuredCommand
from execution.controller import ExecutionResult, SingleActionExecutor
from execution.recovery import ClosedLoopVerifier, VerificationResult
from execution.safety_manager import ActionSafetyManager
from execution.validator import CommandValidator
from intelligence.confidence import ConfidenceManager, UncertaintyDecision
from intelligence.context_manager import BoundContext, ContextConsistencyManager
from intelligence.environment import EnvironmentState
from intelligence.instruction_manager import InstructionManager, InstructionStatus
from intelligence.intent import IntentExtractor, ParsedIntent
from intelligence.predictor import PredictivePreparer
from intelligence.semantic_memory import SemanticEnvironmentMemory
from monitoring.logger import get_logger, setup_logging
from monitoring.metrics import MetricsCollector
from perception.event_detector import EventDetector
from perception.frame_selector import SmartFrameSelector
from perception.ui_detector import UnifiedUIDetector
from reasoning.model import ReasoningModelProvider, build_reasoning_provider
from reasoning.planner import HybridReasoningEngine
from scheduler.event_policy import EventPolicy
from scheduler.event_queue import BoundedEventQueue
from scheduler.event_scheduler import AdaptiveEventScheduler
from storage.database import SQLiteDatabase
from storage.memory_repository import MemoryRepository
from voice.speech_recognition import StreamingASRProvider, TranscriptSegment, build_asr_provider
from voice.vad import VoiceActivityDetector

logger = get_logger("agent.orchestrator")


class ComputerUseAgent:
    """Real-time, freshness-aware, voice-driven computer-use AI agent."""

    def __init__(
        self,
        settings: Settings | None = None,
        capture_backend: ScreenCaptureBackend | str | None = None,
        asr_provider: StreamingASRProvider | None = None,
        reasoning_model: ReasoningModelProvider | None = None,
        db_path: str | None = None,
        dry_run: bool | None = None,
    ) -> None:
        self.settings = settings or load_settings(dotenv_path=None)
        setup_logging(self.settings.log_level, self.settings.log_file)

        self._state_lock = threading.Lock()
        self._running = False
        self._perception_thread: threading.Thread | None = None

        # Subsystem 13: Monitoring
        self.metrics = MetricsCollector()

        # Subsystem 1: Multimodal Input
        backend_choice = capture_backend if capture_backend is not None else self.settings.capture.backend
        self.screen_capture = ScreenCapture(
            target_fps=self.settings.capture.target_fps,
            backend=backend_choice,
            monitor_index=self.settings.capture.monitor_index,
        )
        self.audio_capture = AudioCapture(
            sample_rate=self.settings.voice.sample_rate,
            chunk_ms=self.settings.voice.chunk_ms,
        )
        self.vad = VoiceActivityDetector(backend=self.settings.voice.vad_backend)
        self.asr = asr_provider or build_asr_provider(self.settings.voice.asr_backend)

        # Subsystem 2 & 3: Perception + Adaptive Event Scheduler
        self.frame_buffer = LatestFrameBuffer()
        self.snapshot_ring = SnapshotRingBuffer(capacity=self.settings.scheduler.snapshot_ring_capacity)
        self.selector = SmartFrameSelector(
            pixel_diff_threshold=self.settings.capture.pixel_diff_threshold,
            periodic_refresh_s=self.settings.capture.periodic_refresh_s,
        )
        self.event_detector = EventDetector(
            major_change_threshold=self.settings.capture.major_change_threshold,
            default_ttl_s=self.settings.scheduler.default_event_ttl_s,
        )
        self.event_queue = BoundedEventQueue(
            capacity=self.settings.scheduler.event_queue_capacity,
            policy=EventPolicy(
                aging_boost_per_second=self.settings.scheduler.aging_boost_per_second,
                deadline_urgency_window_s=self.settings.scheduler.deadline_urgency_window_s,
                coalesce_window_s=self.settings.scheduler.coalesce_window_s,
            ),
        )
        self.scheduler = AdaptiveEventScheduler(
            frame_buffer=self.frame_buffer,
            selector=self.selector,
            detector=self.event_detector,
            event_queue=self.event_queue,
            snapshot_ring=self.snapshot_ring,
        )
        self.ui_detector = UnifiedUIDetector()

        # Subsystem 4: Semantic Environment Memory + SQLite
        resolved_db = db_path if db_path is not None else self.settings.db_path
        self.database = SQLiteDatabase(resolved_db)
        self.memory = SemanticEnvironmentMemory(repository=MemoryRepository(self.database))

        # Subsystem 5, 6, 7: Context, Intent, Versioning, Prediction, Confidence
        self.instruction_manager = InstructionManager()
        self.intent_extractor = IntentExtractor()
        self.context_manager = ContextConsistencyManager(self.memory)
        self.confidence_manager = ConfidenceManager(
            min_execute_confidence=self.settings.reasoning.min_execute_confidence,
            min_reuse_confidence=self.settings.reasoning.min_reuse_confidence,
            max_context_age_s=self.settings.reasoning.max_context_age_s,
        )
        self.preparer = PredictivePreparer()

        # Subsystem 8: Hybrid Reasoning
        model = reasoning_model or build_reasoning_provider(
            provider=self.settings.reasoning.provider,
            model=self.settings.reasoning.model,
            timeout_s=self.settings.reasoning.timeout_s,
        )
        self.reasoning_engine = HybridReasoningEngine(model=model)

        # Subsystem 9, 10, 11, 12: Parser, Validation, Safety, Single Executor, Verifier
        self.parser = StreamingCommandParser()
        self.validator = CommandValidator(
            instruction_manager=self.instruction_manager,
            memory=self.memory,
            live_revalidator=self._live_revalidate_target,
        )
        self.safety_manager = ActionSafetyManager(
            require_confirmation_high_risk=self.settings.execution.require_confirmation_high_risk,
        )
        resolved_dry_run = self.settings.execution.dry_run if dry_run is None else dry_run
        self.executor = SingleActionExecutor(
            validator=self.validator,
            safety_manager=self.safety_manager,
            memory=self.memory,
            dry_run=resolved_dry_run,
        )
        self.verifier = ClosedLoopVerifier(max_safe_retries=self.settings.execution.max_safe_retries)

        # Live observable state for UI / telemetry
        self._transcripts: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)
        self._errors: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=100)
        self._planned_actions: list[dict[str, Any]] = []
        self._current_intent: dict[str, Any] | None = None
        self._active_task_status: str = "idle"
        self._clarification_message: str = ""
        self._last_events: list[str] = []
        self._tasks_attempted = 0
        self._tasks_succeeded = 0
        self._perception_started_at: float | None = None
        self._perception_cycles = 0

    def _live_revalidate_target(self, cmd: StructuredCommand):
        """Immediately re-query live DOM / UIA first, then fresh semantic memory."""
        if self.ui_detector.browser_dom.available:
            _, dom_els = self.ui_detector.browser_dom.extract()
            for el in dom_els:
                role_ok = cmd.target.role is None or el.role.lower() == cmd.target.role.lower()
                name_ok = cmd.target.name is None or cmd.target.name.lower() in el.name.lower()
                if role_ok and name_ok and el.visible:
                    return el
        if self.ui_detector.accessibility.available:
            found = self.ui_detector.accessibility.find_element(role=cmd.target.role, name=cmd.target.name)
            if found is not None:
                return found
        matches = self.memory.find_elements(role=cmd.target.role, name=cmd.target.name)
        if cmd.target.element_id:
            exact = [m for m in matches if m.element_id == cmd.target.element_id]
            if exact:
                return exact[0]
        return matches[0] if matches else None

    def _on_captured_frame(self, frame) -> None:
        overwrote, events = self.scheduler.ingest_frame(frame)
        self.metrics.inc("frames_captured")
        if overwrote:
            self.metrics.inc("frames_overwritten")
        self.metrics.inc("events_detected", len(events))
        self.metrics.set_gauge("event_queue_depth", float(self.event_queue.size))
        self.metrics.set_gauge("capture_fps", round(self.screen_capture.measured_fps, 2))

    def observe_once(self) -> EnvironmentState:
        """Capture and inspect a fresh frame synchronously without draining pending scheduler events."""
        frame = self.screen_capture.capture_once()
        self._on_captured_frame(frame)
        perception = self.ui_detector.inspect(
            frame,
            state_version=self.memory.get_state().state_version,
        )
        return self.memory.update(perception)

    def start(self) -> None:
        """Start continuous capture and adaptive perception background loops."""
        with self._state_lock:
            if self._running:
                return
            self._running = True
            self._active_task_status = "listening"
            self._perception_started_at = time.perf_counter()
            self._perception_cycles = 0

        self.screen_capture.start_background(on_frame=self._on_captured_frame)

        interval = 1.0 / max(0.5, self.settings.capture.perception_fps)

        def _perception_loop() -> None:
            next_tick = time.perf_counter()
            while self.is_running:
                now = time.perf_counter()
                sleep_for = next_tick - now
                if sleep_for > 0:
                    time.sleep(min(sleep_for, 0.05))
                    continue
                next_tick = now + interval

                pkg = self.scheduler.next_package(timeout=0)
                if pkg is not None:
                    self._perception_cycles += 1
                    self.metrics.inc("packages_processed")
                    if pkg.important_events:
                        with self._state_lock:
                            self._last_events = [e.event_type.value for e in pkg.important_events[-10:]]
                    should_inspect = (
                        self.memory.get_state().state_version == 0
                        or pkg.refresh_required
                        or bool(pkg.important_events)
                        or (pkg.comparison is not None and pkg.comparison.selected)
                    )
                    if pkg.latest_frame is not None:
                        self.metrics.observe("frame_age_s", pkg.latest_frame.age())
                        if should_inspect:
                            perception = self.ui_detector.inspect(
                                pkg.latest_frame,
                                state_version=self.memory.get_state().state_version,
                            )
                            self.memory.update(perception)
                        else:
                            self.metrics.inc("perception_frames_skipped")
                    if self._perception_started_at:
                        elapsed = max(1e-6, time.perf_counter() - self._perception_started_at)
                        self.metrics.set_gauge("perception_fps", round(self._perception_cycles / elapsed, 2))

        self._perception_thread = threading.Thread(
            target=_perception_loop, name="adaptive-perception", daemon=True
        )
        self._perception_thread.start()
        logger.info("ComputerUseAgent started (backend=%s, dry_run=%s)", self.screen_capture.backend.name, self.executor.dry_run)

    def stop(self) -> None:
        """Stop all background threads, audio capture, and release resources cleanly."""
        with self._state_lock:
            self._running = False
            self._active_task_status = "stopped"
        self.audio_capture.stop()
        self.screen_capture.stop()
        if self._perception_thread is not None:
            self._perception_thread.join(timeout=2.0)
            self._perception_thread = None
        logger.info("ComputerUseAgent stopped")

    def close(self) -> None:
        self.stop()
        self.database.close()

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._running

    def toggle_microphone(self, enable: bool) -> dict[str, Any]:
        """Enable or disable live microphone streaming cleanly."""
        if enable:
            if not self.audio_capture.available:
                self._record_error("microphone", self.audio_capture.last_error or "sounddevice unavailable")
                return {"enabled": False, "available": False, "error": self.audio_capture.last_error}
            started = self.audio_capture.start(on_chunk=self.ingest_audio_chunk)
            if not started:
                self._record_error("microphone", self.audio_capture.last_error)
            return {
                "enabled": started,
                "available": self.audio_capture.available,
                "error": self.audio_capture.last_error,
            }
        self.audio_capture.stop()
        return {"enabled": False, "available": self.audio_capture.available, "error": ""}

    def ingest_audio_chunk(
        self,
        chunk: AudioChunk,
        post_action_observer: Callable[[], EnvironmentState] | None = None,
    ) -> list[dict[str, Any]]:
        """Process one microphone PCM chunk through VAD -> ASR -> Instruction pipeline."""
        vad_ev = self.vad.process(chunk)
        segments = self.asr.feed_audio(chunk, vad_ev)
        results: list[dict[str, Any]] = []
        for seg in segments:
            if seg.speech_start_ts is not None:
                self.metrics.observe("asr_latency_s", max(0.0, seg.timestamp - seg.speech_start_ts))
            results.append(self.handle_transcript_segment(seg, post_action_observer=post_action_observer))
        return results

    def submit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        post_action_observer: Callable[[], EnvironmentState] | None = None,
    ) -> dict[str, Any]:
        """Submit spoken or typed text through the complete agent reasoning & execution loop."""
        seg = self.asr.emit_transcript(text=text, is_final=is_final, instruction_id=instruction_id)
        return self.handle_transcript_segment(seg, post_action_observer=post_action_observer)

    def handle_transcript_segment(
        self,
        segment: TranscriptSegment,
        post_action_observer: Callable[[], EnvironmentState] | None = None,
    ) -> dict[str, Any]:
        """Process a partial or final TranscriptSegment end-to-end."""
        t_start = time.perf_counter()
        with self._state_lock:
            self._transcripts.append(segment.to_dict())
            self._clarification_message = ""

        rec, signal_kind = self.instruction_manager.ingest_transcript(segment)

        # If interruption or a new instruction superseded previous pending work, clean up stale confirmations.
        if signal_kind in {"cancel", "replace", "new_independent"}:
            if signal_kind in {"cancel", "replace"}:
                self.metrics.observe("interruption_latency_s", self.instruction_manager.last_interruption_latency_s)
                self.metrics.inc("interruptions_handled")
            for item in self.safety_manager.list_pending_confirmations():
                if item.command.instruction_id != rec.instruction_id:
                    self.safety_manager.reject_confirmation(item.command.command_id)

        if signal_kind == "cancel":
            with self._state_lock:
                self._active_task_status = "cancelled"
                self._planned_actions = []
                self._current_intent = {"goal": "cancel", "raw_text": segment.text}
            return {
                "instruction_id": rec.instruction_id,
                "version": rec.version,
                "signal": signal_kind,
                "status": "cancelled",
                "results": [],
            }

        t_int0 = time.perf_counter()
        intent: ParsedIntent = self.intent_extractor.extract(rec.text, is_partial=not segment.is_final)
        self.metrics.observe("intent_latency_s", time.perf_counter() - t_int0)

        with self._state_lock:
            self._current_intent = intent.to_dict()

        # Partial speech: predict & prepare ONLY — NEVER execute!
        if not segment.is_final:
            self.preparer.predict(rec.instruction_id, rec.version, [{"goal": intent.goal, "steps": intent.steps}])
            self.preparer.mark_prepared(rec.instruction_id)
            with self._state_lock:
                self._active_task_status = "preparing_partial"
            return {
                "instruction_id": rec.instruction_id,
                "version": rec.version,
                "signal": signal_kind,
                "status": "prepared_not_executed",
                "intent": intent.to_dict(),
                "results": [],
            }

        # Finalized instruction: bind context, check confidence, plan, parse, execute & verify.
        with self._state_lock:
            self._tasks_attempted += 1
            self._active_task_status = "planning"
            self._planned_actions = []

        # Ensure environment state is populated if not yet observed.
        if self.memory.get_state().state_version == 0:
            try:
                self.observe_once()
            except Exception as exc:
                self._record_error("perception", str(exc))

        bound: BoundContext = self.context_manager.bind(
            rec.instruction_id, intent, speech_timestamp=segment.timestamp
        )
        requires_target = bool(intent.target_hint)
        # Validate live foreground window when running against a real OS capture backend.
        window_valid = True
        if self.screen_capture.backend.name in {"mss", "win32"} and bound.active_window:
            from capture.screen import get_active_window_title

            live_title = get_active_window_title()
            if live_title and live_title != bound.active_window:
                window_valid = False
        assessment = self.confidence_manager.assess(
            bound,
            requires_target=requires_target,
            window_valid=window_valid,
            has_ocr_available=self.ui_detector.ocr.available,
        )

        # Refresh screen once if stale.
        if assessment.decision == UncertaintyDecision.REFRESH_SCREEN:
            try:
                self.observe_once()
                bound = self.context_manager.bind(rec.instruction_id, intent)
                assessment = self.confidence_manager.assess(bound, requires_target=requires_target)
            except Exception as exc:
                self._record_error("refresh", str(exc))

        if assessment.decision == UncertaintyDecision.ASK_CLARIFICATION:
            msg = bound.clarification_prompt or f"Please clarify: {rec.text}"
            with self._state_lock:
                self._active_task_status = "needs_clarification"
                self._clarification_message = msg
            return {
                "instruction_id": rec.instruction_id,
                "version": rec.version,
                "signal": signal_kind,
                "status": "needs_clarification",
                "clarification": msg,
                "intent": intent.to_dict(),
                "context": bound.to_dict(),
                "results": [],
            }

        self.instruction_manager.transition(rec.instruction_id, InstructionStatus.AUTHORIZED)
        self.preparer.authorize(rec.instruction_id, rec.version, is_final=True, safety_approved=True)

        with self._state_lock:
            recent_events = list(self._last_events)

        plan_res = self.reasoning_engine.plan(
            instruction_id=rec.instruction_id,
            instruction_version=rec.version,
            intent=intent,
            context=bound,
            recent_events=recent_events,
        )
        self.metrics.observe("planning_latency_s", plan_res.latency_s)
        if plan_res.model_calls:
            self.metrics.inc("model_calls", plan_res.model_calls)
            self.metrics.observe("model_inference_latency_s", plan_res.latency_s)

        if plan_res.error:
            self._record_error("reasoning", plan_res.error)
            self.instruction_manager.transition(rec.instruction_id, InstructionStatus.FAILED)
            with self._state_lock:
                self._active_task_status = "failed"
            return {
                "instruction_id": rec.instruction_id,
                "version": rec.version,
                "signal": signal_kind,
                "status": plan_res.path_used,
                "error": plan_res.error,
                "results": [],
            }

        # Use a fresh parser instance per call so concurrent transcripts never race on _buffer.
        commands = StreamingCommandParser().parse_payload(plan_res.raw_json_commands)
        if not commands:
            err = "No valid structured commands parsed from model output"
            self._record_error("parser", err)
            self.instruction_manager.transition(rec.instruction_id, InstructionStatus.FAILED)
            with self._state_lock:
                self._active_task_status = "failed"
            return {
                "instruction_id": rec.instruction_id,
                "version": rec.version,
                "signal": signal_kind,
                "status": "parse_failed",
                "error": err,
                "results": [],
            }

        with self._state_lock:
            self._planned_actions = [c.to_dict() for c in commands]
            self._active_task_status = "executing"

        self.instruction_manager.transition(rec.instruction_id, InstructionStatus.EXECUTING)
        observer = post_action_observer or self._default_post_action_observer

        step_outcomes: list[dict[str, Any]] = []
        first_action_recorded = False
        all_ok = True
        awaiting_confirmation = False

        for cmd in commands:
            # Re-check interruption before every step.
            if not self.instruction_manager.is_version_current(rec.instruction_id, rec.version):
                step_outcomes.append({"command_id": cmd.command_id, "status": "cancelled_mid_plan"})
                all_ok = False
                break

            if not first_action_recorded:
                now_ts = time.perf_counter()
                self.metrics.observe("instruction_to_action_latency_s", now_ts - t_start)
                if segment.speech_start_ts is not None:
                    self.metrics.observe("speech_to_action_latency_s", max(0.0, now_ts - segment.speech_start_ts))
                first_action_recorded = True

            exec_res, ver_res = self.verifier.execute_with_recovery(
                cmd=cmd,
                executor=self.executor,
                observe_fn=observer,
                authorized=True,
            )
            entry = {
                "timestamp": time.time(),
                "instruction_id": rec.instruction_id,
                "instruction_version": rec.version,
                "path_used": plan_res.path_used,
                "execution": exec_res.to_dict(),
                "verification": {
                    "verified": ver_res.verified,
                    "failure_kind": ver_res.failure_kind.value,
                    "recovery": ver_res.recovery.value,
                    "reason": ver_res.reason,
                    "attempts": ver_res.attempts,
                },
            }
            step_outcomes.append(entry)
            with self._state_lock:
                self._history.appendleft(entry)

            if exec_res.status == "awaiting_confirmation":
                awaiting_confirmation = True
                all_ok = False
                break
            if not ver_res.verified:
                self._record_error("verification", f"{cmd.action}: {ver_res.reason}")
                all_ok = False
                break

        self.metrics.observe("task_completion_latency_s", time.perf_counter() - t_start)
        if awaiting_confirmation:
            status = "awaiting_confirmation"
        elif all_ok:
            with self._state_lock:
                self._tasks_succeeded += 1
            self.instruction_manager.transition(rec.instruction_id, InstructionStatus.COMPLETED)
            status = "completed"
        else:
            status = "failed"

        with self._state_lock:
            self._active_task_status = status

        return {
            "instruction_id": rec.instruction_id,
            "version": rec.version,
            "signal": signal_kind,
            "status": status,
            "path_used": plan_res.path_used,
            "intent": intent.to_dict(),
            "planned_actions": [c.to_dict() for c in commands],
            "results": step_outcomes,
        }

    def _default_post_action_observer(self) -> EnvironmentState:
        """Observe updated screen state after executing an action."""
        try:
            return self.observe_once()
        except Exception:
            return self.memory.get_state()

    def approve_confirmation(
        self,
        command_id: str,
        post_action_observer: Callable[[], EnvironmentState] | None = None,
    ) -> dict[str, Any]:
        """Approve a pending high-risk action and dispatch it safely."""
        cmd = self.safety_manager.approve_confirmation(command_id)
        if cmd is None:
            return {"ok": False, "error": f"No pending confirmation found for {command_id}"}
        observer = post_action_observer or self._default_post_action_observer
        exec_res, ver_res = self.verifier.execute_with_recovery(
            cmd=cmd,
            executor=self.executor,
            observe_fn=observer,
            authorized=True,
        )
        entry = {
            "timestamp": time.time(),
            "instruction_id": cmd.instruction_id,
            "instruction_version": cmd.instruction_version,
            "path_used": "confirmed_action",
            "execution": exec_res.to_dict(),
            "verification": {
                "verified": ver_res.verified,
                "failure_kind": ver_res.failure_kind.value,
                "recovery": ver_res.recovery.value,
                "reason": ver_res.reason,
                "attempts": ver_res.attempts,
            },
        }
        with self._state_lock:
            self._history.appendleft(entry)
            self._active_task_status = "completed" if ver_res.verified else "executed_unverified"
            if ver_res.verified:
                self._tasks_succeeded += 1
        return {"ok": True, "result": entry}

    def reject_confirmation(self, command_id: str) -> dict[str, Any]:
        """Reject a pending high-risk action so it never executes."""
        ok = self.safety_manager.reject_confirmation(command_id)
        if not ok:
            return {"ok": False, "error": f"No pending confirmation found for {command_id}"}
        with self._state_lock:
            self._active_task_status = "rejected_by_user"
            self._history.appendleft(
                {
                    "timestamp": time.time(),
                    "execution": {"command_id": command_id, "status": "rejected_by_user", "reason": "user_denied"},
                    "verification": {"verified": False, "reason": "user_denied"},
                }
            )
        return {"ok": True, "command_id": command_id, "status": "rejected"}

    def interrupt(self, reason: str = "user_interrupt") -> dict[str, Any]:
        """Interrupt active pending instruction immediately."""
        ok, detail = self.instruction_manager.cancel_current(reason=reason)
        cur = self.instruction_manager.get_current()
        if cur is not None:
            self.preparer.discard(cur.instruction_id)
            self.safety_manager.cancel_pending_for_instruction(cur.instruction_id)
        with self._state_lock:
            self._planned_actions = []
            self._active_task_status = "interrupted" if ok else detail
        self.metrics.inc("interruptions_handled")
        return {"interrupted": ok, "detail": detail}

    def _record_error(self, source: str, message: str) -> None:
        with self._state_lock:
            self._errors.appendleft({"timestamp": time.time(), "source": source, "message": message})
        logger.warning("[%s] %s", source, message)

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return complete real-time snapshot powering the UI and telemetry endpoints."""
        cur = self.instruction_manager.get_current()
        env = self.memory.get_state()
        snap = self.metrics.snapshot()
        pending = [c.to_dict() for c in self.safety_manager.list_pending_confirmations()]
        with self._state_lock:
            tasks_attempted = self._tasks_attempted
            tasks_succeeded = self._tasks_succeeded
            transcripts = list(self._transcripts)
            planned = list(self._planned_actions)
            history = list(self._history)
            errors = list(self._errors)
            intent = dict(self._current_intent) if self._current_intent else None
            task_status = self._active_task_status
            clarification = self._clarification_message
            running = self._running

        success_rate = (tasks_succeeded / tasks_attempted) if tasks_attempted else 0.0
        recovery_rate = (
            self.verifier.total_recoveries_succeeded / self.verifier.total_recoveries_attempted
            if self.verifier.total_recoveries_attempted
            else 0.0
        )

        return {
            "running": running,
            "dry_run": self.executor.dry_run,
            "task_status": task_status,
            "clarification": clarification,
            "microphone": {
                "enabled": self.audio_capture.enabled,
                "available": self.audio_capture.available,
                "error": self.audio_capture.last_error,
                "vad_backend": self.vad.backend_name,
                "asr_provider": self.asr.name,
                "asr_available": self.asr.available,
                "asr_unavailable_reason": self.asr.unavailable_reason,
            },
            "providers": {
                "capture_backend": self.screen_capture.backend.name,
                "reasoning_provider": self.reasoning_engine.model.name,
                "reasoning_available": self.reasoning_engine.model.available,
                "reasoning_unavailable_reason": self.reasoning_engine.model.unavailable_reason,
                "pydantic_active": PYDANTIC_ACTIVE,
                "accessibility_available": self.ui_detector.accessibility.available,
                "browser_dom_available": self.ui_detector.browser_dom.available,
                "ocr_available": self.ui_detector.ocr.available,
            },
            "environment": {
                "state_version": env.state_version,
                "application": env.application,
                "active_window": env.active_window,
                "element_count": len(env.elements),
                "state_age_s": round(env.age(), 4),
            },
            "current_instruction": (
                {
                    "instruction_id": cur.instruction_id,
                    "version": cur.version,
                    "text": cur.text,
                    "status": cur.status.value,
                    "cancelled": cur.cancelled,
                    "irreversible_in_flight": cur.irreversible_in_flight,
                }
                if cur is not None
                else None
            ),
            "current_intent": intent,
            "transcripts": transcripts[-15:],
            "planned_actions": planned,
            "pending_confirmations": pending,
            "history": history[:25],
            "errors": errors[:20],
            "metrics": {
                "capture_fps": round(self.screen_capture.measured_fps, 2),
                "perception_fps": snap["gauges"].get("perception_fps", 0.0),
                "frame_age_s": snap["timings"].get("frame_age_s", {}),
                "event_queue": self.event_queue.stats(),
                "frame_buffer": self.frame_buffer.stats(),
                "model_calls": self.reasoning_engine.total_model_calls,
                "fast_path_calls": self.reasoning_engine.total_fast_path_calls,
                "cache_hits": self.reasoning_engine.total_cache_hits,
                "total_tokens": self.reasoning_engine.total_tokens,
                "estimated_cost_usd": round(self.reasoning_engine.total_estimated_cost_usd, 6),
                "tasks_attempted": tasks_attempted,
                "tasks_succeeded": tasks_succeeded,
                "task_success_rate": round(success_rate, 4),
                "recovery_rate": round(recovery_rate, 4),
                "interruptions_handled": snap["counters"].get("interruptions_handled", 0),
                "resources": snap["resources"],
                "timings": snap["timings"],
            },
        }
