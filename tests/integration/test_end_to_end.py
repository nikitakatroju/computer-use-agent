"""End-to-end integration tests for ComputerUseAgent and AgentWebConsole HTTP API."""

from __future__ import annotations

import json
import time
import urllib.request

from agent.orchestrator import ComputerUseAgent
from capture.audio import SyntheticAudioSource
from perception.vision import UIElement
from ui.web_console import AgentWebConsole


def test_full_agent_end_to_end_pipeline():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    agent.start()
    time.sleep(0.15)

    # Inject a realistic page with multiple search results.
    frame = agent.screen_capture.capture_once()
    frame.active_window = "Google Chrome - Internships"
    frame.metadata["elements"] = [
        UIElement("res1", "link", "Result 1", (50, 120, 400, 150), "dom", 0.99),
        UIElement("res2", "link", "Result 2", (50, 170, 400, 200), "dom", 0.99),
    ]
    agent.memory.update(agent.ui_detector.inspect(frame, state_version=agent.memory.get_state().state_version))

    def _next_win(name: str):
        def _obs():
            f = agent.screen_capture.capture_once()
            f.active_window = name
            return agent.memory.update(agent.ui_detector.inspect(f, state_version=agent.memory.get_state().state_version))
        return _obs

    # 1. Partial speech prepared, NOT executed.
    r_part = agent.submit_transcript("Open Chrome and search", is_final=False)
    assert r_part["status"] == "prepared_not_executed"

    # 2. Final ordinal instruction executes & verifies.
    r_ord = agent.submit_transcript(
        "Actually, open the second result instead.",
        is_final=True,
        instruction_id=agent.asr.next_instruction_id(),  # type: ignore[attr-defined]
        post_action_observer=_next_win("Result 2 - Chrome"),
    )
    assert r_ord["status"] == "completed"
    assert r_ord["planned_actions"][0]["target"]["name"] == "Result 2"

    # 3. Synthetic microphone audio flows through VAD -> ASR -> execution.
    src = SyntheticAudioSource()
    agent.asr.queue_utterance("Scroll down")  # type: ignore[attr-defined]
    agent.ingest_audio_chunk(src.make_speech_tone(timestamp=time.perf_counter()))
    for _ in range(12):
        agent.ingest_audio_chunk(src.make_silence(timestamp=time.perf_counter()))

    snap = agent.get_state_snapshot()
    assert snap["metrics"]["frame_buffer"]["pushed"] > 0
    assert snap["metrics"]["frame_buffer"]["capacity"] == 1
    assert len(agent.memory.recent_interactions(limit=10)) >= 1
    agent.close()


def test_web_console_routes_and_confirmation_flow():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    console = AgentWebConsole(agent, host="127.0.0.1", port=0)

    try:
        code, ctype, html = console.handle_request("GET", "/")
        assert code == 200 and "text/html" in ctype and b"Computer-Use AI Agent" in html

        code, _, raw = console.handle_request("POST", "/api/start", {})
        assert code == 200 and json.loads(raw)["running"] is True
        time.sleep(0.1)

        # Partial speech prepared, NOT executed.
        code, _, raw = console.handle_request("POST", "/api/transcript", {"text": "Open Chrome", "is_final": False})
        assert code == 200 and json.loads(raw)["status"] == "prepared_not_executed"

        # High-risk command pauses for confirmation in UI.
        code, _, raw = console.handle_request("POST", "/api/transcript", {"text": "Delete secret.docx", "is_final": True})
        assert code == 200 and json.loads(raw)["status"] == "awaiting_confirmation"

        code, _, state_raw = console.handle_request("GET", "/api/state")
        state = json.loads(state_raw)
        assert code == 200
        assert len(state["pending_confirmations"]) == 1
        cid = state["pending_confirmations"][0]["command_id"]

        # Reject destructive action via UI API.
        code, _, rej_raw = console.handle_request("POST", "/api/confirm", {"command_id": cid, "decision": "reject"})
        assert code == 200 and json.loads(rej_raw)["ok"] is True

        # Microphone toggle reports honest status without crashing.
        code, _, mic_raw = console.handle_request("POST", "/api/mic", {"enabled": True})
        assert code == 200 and "available" in json.loads(mic_raw)

        # Interrupt & stop cleanly.
        code, _, _ = console.handle_request("POST", "/api/interrupt", {"reason": "test_interrupt"})
        assert code == 200
        code, _, stop_raw = console.handle_request("POST", "/api/stop", {})
        assert code == 200 and json.loads(stop_raw)["running"] is False
    finally:
        agent.close()
