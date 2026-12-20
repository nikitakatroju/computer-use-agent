"""Security & bug-regression tests verifying every issue discovered in the technical audit."""

from __future__ import annotations

import json
import threading
import time

import pytest

from agent.orchestrator import ComputerUseAgent
from capture.audio import SyntheticAudioSource
from capture.frame_buffer import ScreenFrame
from capture.screen import DEFAULT_THUMB_H, DEFAULT_THUMB_W, make_grayscale_thumbnail_from_rgb
from config.policies import EventType, RiskLevel
from execution.command_parser import StreamingCommandParser
from execution.command_schema import CommandSchemaError, StructuredCommand
from execution.controller import SingleActionExecutor
from execution.safety_manager import ActionSafetyManager, SafetyDecision
from execution.validator import CommandValidator
from intelligence.instruction_manager import InstructionManager, InstructionStatus
from intelligence.semantic_memory import SemanticEnvironmentMemory
from monitoring.benchmark import run_frame_buffering_benchmark, run_realtime_threaded_benchmark
from perception.event_detector import EventDetector
from perception.frame_selector import FrameComparison
from perception.vision import PerceptionResult, UIElement
from reasoning.model import GeminiReasoningProvider, OpenAIReasoningProvider
from scheduler.event_scheduler import AdaptiveEventScheduler
from storage.database import SQLiteDatabase
from ui.web_console import AgentWebConsole
from voice.interruption import InterruptionDetector
from voice.speech_recognition import DeepgramStreamingASR, MockStreamingASR, OpenAIWhisperASR
from voice.vad import VADEvent


def _cmd(**overrides) -> dict:
    base = {
        "command_id": "cmd_sec_01",
        "instruction_id": "inst_01",
        "instruction_version": 1,
        "action": "click",
        "target": {"role": "button", "name": "OK"},
        "parameters": {},
        "expected_result": "ok",
        "state_version": 1,
        "risk_level": "low",
    }
    base.update(overrides)
    return base


# --- 1. Web Console Security (Auth, CSRF, Host Binding, XSS) ---


def test_web_console_refuses_non_loopback_by_default():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    try:
        with pytest.raises(ValueError, match="non-loopback"):
            AgentWebConsole(agent, host="0.0.0.0", port=0)
    finally:
        agent.close()


def test_web_console_enforces_token_and_origin_when_auth_enabled():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    console = AgentWebConsole(agent, host="127.0.0.1", port=0)
    try:
        # Missing token -> 401 Unauthorized.
        code, _, _ = console.handle_request("POST", "/api/transcript", {"text": "Scroll down"}, headers={}, require_auth=True)
        assert code == 401

        # Wrong token -> 401 Unauthorized.
        code, _, _ = console.handle_request(
            "POST", "/api/confirm", {"command_id": "c1", "decision": "approve"},
            headers={"X-Agent-Token": "wrong-token"},
            require_auth=True,
        )
        assert code == 401

        # Cross-origin CSRF attempt -> 403 Forbidden even with valid token.
        code, _, _ = console.handle_request(
            "POST", "/api/transcript", {"text": "Scroll down"},
            headers={"X-Agent-Token": console.auth_token, "Origin": "https://evil.example", "Host": "127.0.0.1:8765"},
            require_auth=True,
        )
        assert code == 403

        # Same loopback origin + valid token -> 200 OK.
        code, _, _ = console.handle_request(
            "GET", "/api/state",
            headers={"X-Agent-Token": console.auth_token, "Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765"},
            require_auth=True,
        )
        assert code == 200

        # HTML must NOT contain inline onclick interpolation for confirmation buttons.
        code, _, html = console.handle_request("GET", "/", require_auth=True)
        assert code == 200
        assert b"onclick=\"decideConfirm" not in html
        assert console.auth_token.encode("utf-8") in html
    finally:
        agent.close()


# --- 2. Command Schema & Safety Floor Security ---


def test_safety_policy_floor_prevents_risk_downgrade_bypass():
    safety = ActionSafetyManager(require_confirmation_high_risk=True)
    # Untrusted LLM claims risk_level="low" on HIGH-risk move_file!
    cmd = StructuredCommand.from_dict(
        _cmd(
            action="move_file",
            target={},
            parameters={"source": "a.pdf", "destination": "Research"},
            risk_level="low",
        )
    )
    ev = safety.evaluate(cmd, authorized=True)
    assert ev.decision == SafetyDecision.REQUIRE_CONFIRMATION
    assert ev.requires_confirmation is True


def test_schema_blocks_nested_shell_keys_xss_ids_traversal_and_unsafe_urls():
    # XSS / shell chars in command_id rejected.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(command_id="cmd_1');alert(1);//"))

    # Nested forbidden shell key rejected.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(parameters={"nested": [{"shell": "whoami"}]}))

    # Unsafe URL schemes rejected; https accepted.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(action="navigate_url", target={}, parameters={"url": "javascript:alert(1)"}))
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(action="navigate_url", target={}, parameters={"url": "file:///C:/Windows/win.ini"}))
    ok_url = StructuredCommand.from_dict(_cmd(action="navigate_url", target={}, parameters={"url": "https://example.com"}))
    assert ok_url.action == "navigate_url"

    # Path traversal rejected in filesystem actions.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(action="delete_file", target={}, parameters={"target": "../../important.db"}, risk_level="critical"))
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(action="create_folder", target={}, parameters={"name": "..\\System32"}, risk_level="medium"))

    # Excessive wait duration rejected.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_cmd(action="wait", target={}, parameters={"seconds": 600}))


# --- 3. Cloud Provider Contract & Credential Hygiene (No Live Keys Needed) ---


def test_gemini_puts_api_key_in_header_never_in_url_and_supports_multimodal():
    provider = GeminiReasoningProvider(api_key="TEST_SECRET_KEY_123", model="gemini-2.5-flash")
    req = provider.build_request(
        instruction_id="i1",
        instruction_version=1,
        instruction_text="Click Submit",
        state_version=2,
        elements=[{"id": "b1", "role": "button", "name": "Submit"}],
        events=[],
        active_window="Chrome",
        screenshot_b64="AAAA",
    )
    assert "TEST_SECRET_KEY_123" not in req.full_url
    assert req.get_header("X-goog-api-key") == "TEST_SECRET_KEY_123"
    body = json.loads(req.data.decode("utf-8"))
    parts = body["contents"][0]["parts"]
    assert any("inline_data" in p and p["inline_data"]["data"] == "AAAA" for p in parts)


def test_openai_builds_multimodal_bearer_request():
    provider = OpenAIReasoningProvider(api_key="TEST_OAI_KEY_456", model="gpt-4o-mini")
    req = provider.build_request(
        instruction_id="i1",
        instruction_version=1,
        instruction_text="Click Submit",
        state_version=2,
        elements=[],
        events=[],
        active_window="Chrome",
        screenshot_b64="BBBB",
    )
    assert req.get_header("Authorization") == "Bearer TEST_OAI_KEY_456"
    body = json.loads(req.data.decode("utf-8"))
    user_msg = body["messages"][1]["content"]
    assert isinstance(user_msg, list)
    assert any(p.get("type") == "image_url" for p in user_msg)


def test_asr_pcm_buffers_are_strictly_bounded():
    src = SyntheticAudioSource(sample_rate=16000, chunk_ms=30)
    for cls in (DeepgramStreamingASR, OpenAIWhisperASR):
        asr = cls(api_key="dummy_key_no_network")
        asr.max_buffer_seconds = 1  # 32,000 bytes cap
        chunk = src.make_speech_tone()
        asr.feed_audio(chunk, VADEvent(0.0, True, 5000.0, "speech_start"))
        for i in range(100):  # 3 seconds of continuous speech (> 1s cap)
            asr.feed_audio(chunk, VADEvent(i * 0.03, True, 5000.0, "speech_continue"))
        assert len(asr._pcm_buffer) <= 16000 * 2 * 1


# --- 4. Live Executor Honesty & Validator Regressions ---


def test_live_executor_never_falsely_reports_executed_for_unimplemented_actions():
    mem = SemanticEnvironmentMemory()
    mem.update(PerceptionResult(time.perf_counter(), "Desktop", "Desktop", "desktop_window", []))
    inst = InstructionManager()
    rec, _ = inst.ingest_transcript(MockStreamingASR().emit_transcript("Create folder Test", is_final=True))
    inst.transition(rec.instruction_id, InstructionStatus.AUTHORIZED)

    # Inject a stub pyautogui so we reach the live action dispatch branch without real OS clicks.
    execu = SingleActionExecutor(CommandValidator(inst, mem), ActionSafetyManager(), mem, dry_run=False)
    execu._pyautogui = object()
    cmd = StructuredCommand.from_dict(
        _cmd(
            command_id="cmd_live_unimpl",
            instruction_id=rec.instruction_id,
            instruction_version=rec.version,
            action="create_folder",
            target={},
            parameters={"name": "Test"},
            state_version=1,
            risk_level="medium",
        )
    )
    res = execu.execute(cmd, authorized=True)
    assert res.status == "failed"
    assert "not implemented" in res.reason.lower()


def test_validator_rejects_missing_type_text_target_and_invalidated_coords():
    mem = SemanticEnvironmentMemory(coord_ttl_s=10.0)
    now = time.perf_counter()
    mem.update(PerceptionResult(now, "Chrome", "Google Chrome", "browser_page", []))
    inst = InstructionManager()
    rec, _ = inst.ingest_transcript(MockStreamingASR().emit_transcript("Search Python", is_final=True))
    val = CommandValidator(inst, mem)

    # Missing semantic textbox for type_text must be rejected.
    type_cmd = StructuredCommand.from_dict(
        _cmd(
            instruction_id=rec.instruction_id,
            instruction_version=rec.version,
            action="type_text",
            target={"role": "textbox", "name": "Search"},
            parameters={"text": "Python"},
            state_version=1,
        )
    )
    r1 = val.validate(type_cmd)
    assert not r1.valid and r1.reason == "semantic_target_not_found"

    # Explicit coordinate invalidation rejects raw x/y click even with matching state_version!
    mem.invalidate_coordinates()
    xy_cmd = StructuredCommand.from_dict(
        _cmd(
            instruction_id=rec.instruction_id,
            instruction_version=rec.version,
            action="click",
            target={"x": 100, "y": 200},
            state_version=mem.get_state().state_version,
        )
    )
    r2 = val.validate(xy_cmd)
    assert not r2.valid and r2.reason == "stale_raw_coordinates"


# --- 5. Event Deduplication, Parser Recovery, Interruption & DB Idempotency ---


def test_event_detector_deduplicates_multi_signal_frame():
    det = EventDetector()
    w, h = DEFAULT_THUMB_W, DEFAULT_THUMB_H
    rgb = bytes([220] * (w * h * 3))
    frame = ScreenFrame(
        frame_id=2,
        timestamp=1.0,
        wall_time=time.time(),
        width=w,
        height=h,
        image=rgb,
        active_window="Error Dialog",
        backend="test",
        thumbnail=make_grayscale_thumbnail_from_rgb(rgb, w, h, w, h),
        thumb_width=w,
        thumb_height=h,
        metadata={"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value},
    )
    cmp = FrameComparison(0.5, 0.25, 0.1, 20, 0.9, True, False, 0.033, False, True, ["active_window_changed"])
    events = det.detect(frame, cmp)
    assert sum(1 for e in events if e.event_type == EventType.ERROR_DIALOG) == 1


def test_streaming_parser_recovers_after_malformed_leading_brace():
    parser = StreamingCommandParser()
    valid = json.dumps(_cmd(command_id="cmd_ok_1"))
    stream = f"Here is {{not valid json}} and now {valid}"
    cmds = parser.feed(stream)
    assert len(cmds) == 1 and cmds[0].command_id == "cmd_ok_1"
    assert parser.rejected_count >= 1


def test_interruption_classifies_dont_do_that_with_followup_as_replace():
    det = InterruptionDetector()
    asr = MockStreamingASR()
    sig = det.classify(asr.emit_transcript("Don't do that. Open YouTube.", is_final=True), has_active_instruction=True)
    assert sig.kind == "replace"
    sig_cancel = det.classify(asr.emit_transcript("Don't do that.", is_final=True), has_active_instruction=True)
    assert sig_cancel.kind == "cancel"


def test_sqlite_close_is_idempotent_and_scheduler_is_thread_safe():
    db = SQLiteDatabase(":memory:")
    db.close()
    db.close()  # Must not raise

    sched = AdaptiveEventScheduler()
    w, h = DEFAULT_THUMB_W, DEFAULT_THUMB_H
    rgb = bytes([120] * (w * h * 3))
    thumb = make_grayscale_thumbnail_from_rgb(rgb, w, h, w, h)
    errors: list[Exception] = []

    def worker(offset: int) -> None:
        try:
            for i in range(30):
                fr = ScreenFrame(offset * 100 + i, time.perf_counter(), time.time(), w, h, rgb, "Win", "t", thumb, w, h)
                sched.ingest_frame(fr)
                if i % 5 == 0:
                    sched.next_package(timeout=0)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# --- 6. Benchmark Validity Regression (No Artificial 0.0000 s Frame Age) ---


def test_benchmarks_measure_realistic_nonzero_frame_age():
    fb = run_frame_buffering_benchmark(total_frames=90, capture_fps=30.0, perception_fps=2.0)
    by_name = {r["strategy"]: r for r in fb["results"]}
    for key in ("Latest Frame (Baseline B)", "Hybrid (Latest + Events)"):
        assert 0.001 < by_name[key]["avg_frame_age_s"] < 0.05
    # After event deduplication, hybrid peak queue stays tightly bounded (1 popup open + close + window restore <= 5).
    assert by_name["Hybrid (Latest + Events)"]["peak_queue_size"] <= 5

    rt = run_realtime_threaded_benchmark(duration_s=1.0, capture_fps=30.0, perception_fps=2.0)
    rt_by = {r["strategy"]: r for r in rt["results"]}
    assert rt_by["Hybrid (Latest + Events)"]["avg_frame_age_s"] > 0.0
    assert rt_by["Hybrid (Latest + Events)"]["event_miss_rate"] == 0.0
