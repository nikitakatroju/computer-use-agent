"""Reliability & safety tests: slow AI, popups, stale targets, model errors, destructive gates."""

from __future__ import annotations

import time

from agent.orchestrator import ComputerUseAgent
from capture.frame_buffer import ScreenFrame
from capture.screen import DEFAULT_THUMB_H, DEFAULT_THUMB_W, make_grayscale_thumbnail_from_rgb
from config.policies import EventType, RiskLevel
from execution.command_schema import StructuredCommand
from perception.vision import PerceptionResult, UIElement
from reasoning.model import MockReasoningModel


def _frame(fid: int, ts: float, window: str, fill: int = 100, meta: dict | None = None) -> ScreenFrame:
    w, h = DEFAULT_THUMB_W, DEFAULT_THUMB_H
    rgb = bytes([fill] * (w * h * 3))
    return ScreenFrame(
        frame_id=fid,
        timestamp=ts,
        wall_time=time.time(),
        width=w,
        height=h,
        image=rgb,
        active_window=window,
        backend="test",
        thumbnail=make_grayscale_thumbnail_from_rgb(rgb, w, h, w, h),
        thumb_width=w,
        thumb_height=h,
        metadata=meta or {},
    )


def test_slow_consumer_fast_producer_preserves_freshness_and_popups():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    # Producer pushes 30 frames (30 FPS) while consumer only polls twice (2 FPS).
    for i in range(1, 31):
        meta = {}
        win = "Google Chrome"
        fill = 100
        if i == 7:
            win = "Critical Error"
            fill = 230
            meta = {"popup_active": True, "popup_kind": "error", "event_hint": EventType.ERROR_DIALOG.value}
        agent._on_captured_frame(_frame(i, i / 30.0, win, fill, meta))

    assert agent.frame_buffer.size == 1  # Never unbounded!
    pkg = agent.scheduler.next_package(timeout=0, now=1.01)
    assert pkg is not None
    assert pkg.latest_frame is not None and pkg.latest_frame.frame_id == 30
    assert any(e.event_type == EventType.ERROR_DIALOG for e in pkg.important_events)
    agent.close()


def test_model_timeout_network_error_malformed_and_disallowed_shell_handled_safely():
    for fail_mode, expected_status in [
        ("timeout", "error"),
        ("network_error", "error"),
        ("malformed_json", "parse_failed"),
        ("disallowed_action", "parse_failed"),
    ]:
        agent = ComputerUseAgent(
            capture_backend="synthetic",
            reasoning_model=MockReasoningModel(fail_mode=fail_mode),
            db_path=":memory:",
            dry_run=True,
        )
        res = agent.submit_transcript("Do an unfamiliar complex desktop workflow", is_final=True)
        assert res["status"] == expected_status
        assert len(agent.executor.executed_log) == 0  # Zero unsafe executions!
        agent.close()


def test_destructive_actions_require_confirmation_and_prevent_duplicates():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    r = agent.submit_transcript("Delete important_database.sql", is_final=True)
    assert r["status"] == "awaiting_confirmation"
    pending = agent.safety_manager.list_pending_confirmations()
    assert len(pending) == 1
    cmd = pending[0].command

    # Trying to execute directly without approval still stays blocked.
    res_unapproved = agent.executor.execute(cmd, authorized=True)
    assert res_unapproved.status == "awaiting_confirmation"

    # Approving executes once (in dry_run); replaying same command_id is duplicate_blocked!
    def _obs():
        f = agent.screen_capture.capture_once()
        f.active_window = "After Delete"
        return agent.memory.update(agent.ui_detector.inspect(f, state_version=agent.memory.get_state().state_version))

    app = agent.approve_confirmation(cmd.command_id, post_action_observer=_obs)
    assert app["ok"] is True
    assert app["result"]["execution"]["status"] == "dry_run"

    replay = agent.executor.execute(cmd, authorized=True)
    assert replay.status == "duplicate_blocked"
    agent.close()


def test_stale_targets_and_expired_raw_coordinates_rejected():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    now = time.perf_counter()
    agent.memory.update(
        PerceptionResult(
            now,
            "Window A",
            "AppA",
            "desktop_window",
            [UIElement("btn1", "button", "Save", (10, 10, 80, 40), "accessibility", 0.98, observed_at=now)],
        )
    )
    rec, _ = agent.instruction_manager.ingest_transcript(
        agent.asr.emit_transcript("Click Save", is_final=True)
    )

    # 1. Window changes -> target rejected!
    agent.memory.update(PerceptionResult(time.perf_counter(), "Window B", "AppB", "desktop_window", []))
    stale_win_cmd = StructuredCommand.from_dict(
        {
            "command_id": "c_stale_win",
            "instruction_id": rec.instruction_id,
            "instruction_version": rec.version,
            "action": "click",
            "target": {"role": "button", "name": "Save"},
            "parameters": {},
            "expected_result": "Saved",
            "state_version": 1,
            "risk_level": RiskLevel.LOW.value,
            "expected_window": "Window A",
        }
    )
    res1 = agent.executor.execute(stale_win_cmd, authorized=True)
    assert res1.status == "rejected"

    # 2. Raw coordinates from stale state -> rejected!
    agent.memory.coord_ttl_s = 0.01
    time.sleep(0.03)
    raw_coord_cmd = StructuredCommand.from_dict(
        {
            "command_id": "c_stale_xy",
            "instruction_id": rec.instruction_id,
            "instruction_version": rec.version,
            "action": "click",
            "target": {"x": 45, "y": 25},
            "parameters": {},
            "expected_result": "Clicked",
            "state_version": agent.memory.get_state().state_version,
            "risk_level": RiskLevel.LOW.value,
        }
    )
    res2 = agent.executor.execute(raw_coord_cmd, authorized=True)
    assert res2.status == "rejected" and "stale_raw_coordinates" in res2.reason
    agent.close()


def test_superseded_instruction_cannot_execute_pending_commands():
    agent = ComputerUseAgent(capture_backend="synthetic", db_path=":memory:", dry_run=True)
    r1 = agent.submit_transcript("Open Chrome and search Python", is_final=False)
    old_id, old_v = r1["instruction_id"], r1["version"]

    # New instruction replaces v1.
    agent.submit_transcript(
        "Actually, open YouTube instead.",
        is_final=True,
        instruction_id=agent.asr.next_instruction_id(),  # type: ignore[attr-defined]
    )

    obsolete_cmd = StructuredCommand.from_dict(
        {
            "command_id": "c_obsolete_1",
            "instruction_id": old_id,
            "instruction_version": old_v,
            "action": "open_app",
            "target": {},
            "parameters": {"app": "chrome"},
            "expected_result": "must be rejected",
            "state_version": agent.memory.get_state().state_version,
            "risk_level": RiskLevel.LOW.value,
        }
    )
    res = agent.executor.execute(obsolete_cmd, authorized=True)
    assert res.status == "rejected" and "superseded" in res.reason
    agent.close()
