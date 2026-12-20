"""Unit tests for Subsystems 5, 7, 8, 9, 10, 11, and 12."""

from __future__ import annotations

import threading
import time

import pytest

from config.policies import RiskLevel
from execution.command_parser import StreamingCommandParser
from execution.command_schema import PYDANTIC_ACTIVE, CommandSchemaError, StructuredCommand
from execution.controller import SingleActionExecutor
from execution.recovery import ClosedLoopVerifier, FailureKind, RecoveryAction
from execution.safety_manager import ActionSafetyManager, SafetyDecision
from execution.validator import CommandValidator
from intelligence.confidence import ConfidenceManager, UncertaintyDecision
from intelligence.context_manager import ContextConsistencyManager
from intelligence.instruction_manager import InstructionManager, InstructionStatus
from intelligence.intent import IntentExtractor
from intelligence.predictor import PredictivePreparer, PreparationStage
from intelligence.semantic_memory import SemanticEnvironmentMemory
from perception.vision import PerceptionResult, UIElement
from reasoning.model import GeminiReasoningProvider, MockReasoningModel, OpenAIReasoningProvider
from reasoning.planner import HybridReasoningEngine
from voice.speech_recognition import MockStreamingASR


def _valid_cmd_dict(**overrides):
    base = {
        "command_id": "cmd_001",
        "instruction_id": "inst_001",
        "instruction_version": 1,
        "action": "click",
        "target": {"role": "button", "name": "Submit"},
        "parameters": {},
        "expected_result": "Form submitted",
        "state_version": 1,
        "risk_level": "low",
    }
    base.update(overrides)
    return base


def test_pydantic_strict_schema_validation():
    assert PYDANTIC_ACTIVE, "pydantic should be active in project .venv"
    cmd = StructuredCommand.from_dict(_valid_cmd_dict())
    assert cmd.action == "click"

    # Reject unknown/shell action.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_valid_cmd_dict(action="exec_shell"))

    # Reject bool masquerading as int.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_valid_cmd_dict(instruction_version=True))

    # Reject negative coordinates.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_valid_cmd_dict(target={"x": -5, "y": 10}))

    # Reject extra unexpected fields.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_valid_cmd_dict(injected_field="boom"))

    # Reject forbidden shell parameter keys.
    with pytest.raises(CommandSchemaError):
        StructuredCommand.from_dict(_valid_cmd_dict(parameters={"shell": "del *"}))


def test_streaming_command_parser_rejects_incomplete_json():
    parser = StreamingCommandParser()
    assert parser.feed('{"command_id": "c1", "action": "click"') == []
    assert parser.has_incomplete_data

    # Feed complete command split across two chunks.
    parser.reset()
    raw = (
        '{"command_id":"cmd_1","instruction_id":"i1","instruction_version":1,'
        '"action":"scroll","target":{},"parameters":{"amount":-3},'
        '"expected_result":"scrolled","state_version":1,"risk_level":"low"}'
    )
    assert parser.feed(raw[:40]) == []
    cmds = parser.feed(raw[40:])
    assert len(cmds) == 1 and cmds[0].action == "scroll"


def test_context_resolution_ordinals_and_ambiguous_clarification():
    mem = SemanticEnvironmentMemory()
    now = time.perf_counter()
    mem.update(
        PerceptionResult(
            now,
            "Google Chrome",
            "Google Chrome",
            "browser_page",
            [
                UIElement("b1", "button", "Cancel", (10, 10, 90, 40), "dom", 0.96, observed_at=now),
                UIElement("b2", "button", "Submit", (100, 10, 180, 40), "dom", 0.96, observed_at=now),
                UIElement("r1", "link", "Alpha", (10, 100, 300, 130), "dom", 0.98, observed_at=now),
                UIElement("r2", "link", "Beta", (10, 150, 300, 180), "dom", 0.98, observed_at=now),
            ],
        )
    )
    ctx_mgr = ContextConsistencyManager(mem)
    conf_mgr = ConfidenceManager()
    ext = IntentExtractor()

    # Ordinal target resolves unambiguously to Beta.
    bound_ord = ctx_mgr.bind("i1", ext.extract("Open the second result"), speech_timestamp=now)
    assert len(bound_ord.candidate_targets) == 1 and bound_ord.candidate_targets[0].name == "Beta"
    assert conf_mgr.assess(bound_ord, requires_target=True).decision == UncertaintyDecision.PROCEED

    # "Click that button" with 2 unfocused buttons -> asks clarification!
    bound_amb = ctx_mgr.bind("i2", ext.extract("Click that button"), speech_timestamp=now)
    assert bound_amb.is_ambiguous and "Cancel" in bound_amb.clarification_prompt
    assert conf_mgr.assess(bound_amb, requires_target=True).decision == UncertaintyDecision.ASK_CLARIFICATION


def test_predictive_preparer_never_authorizes_partial():
    prep = PredictivePreparer()
    p = prep.predict("inst_1", 1, [{"action": "scroll"}])
    assert p.stage == PreparationStage.PREDICTED and not p.is_executable()
    prep.mark_prepared("inst_1")
    assert p.stage == PreparationStage.PREPARED and not p.is_executable()
    # Partial cannot authorize!
    assert prep.authorize("inst_1", 1, is_final=False, safety_approved=True) is None
    assert not p.is_executable()
    # Final + version matched + safety approved promotes to EXECUTABLE.
    assert prep.authorize("inst_1", 1, is_final=True, safety_approved=True) is not None
    assert p.is_executable()


def test_hybrid_reasoning_fast_path_cache_and_provider_unavailable(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not GeminiReasoningProvider().available
    assert not OpenAIReasoningProvider().available

    mem = SemanticEnvironmentMemory()
    now = time.perf_counter()
    mem.update(PerceptionResult(now, "Chrome", "Google Chrome", "browser_page", []))
    ctx_mgr = ContextConsistencyManager(mem)
    ext = IntentExtractor()
    engine = HybridReasoningEngine(model=MockReasoningModel())

    # Deterministic fast path -> 0 model calls.
    it_fp = ext.extract("Scroll down")
    res_fp = engine.plan("i1", 1, it_fp, ctx_mgr.bind("i1", it_fp, now))
    assert res_fp.path_used == "fast_path" and engine.total_model_calls == 0

    # Complex task -> AI model call (1), then repeated on same state_version -> cache hit (still 1).
    it_ai = ext.extract("Open Chrome and search for pytest")
    ctx_ai = ctx_mgr.bind("i2", it_ai, now)
    res_ai1 = engine.plan("i2", 2, it_ai, ctx_ai)
    assert res_ai1.path_used == "ai_model" and engine.total_model_calls == 1

    res_ai2 = engine.plan("i3", 3, it_ai, ctx_ai)
    assert res_ai2.path_used == "cache" and engine.total_model_calls == 1


def test_single_executor_serialization_and_dom_preference():
    mem = SemanticEnvironmentMemory()
    now = time.perf_counter()
    mem.update(
        PerceptionResult(
            now,
            "Chrome",
            "Google Chrome",
            "browser_page",
            [UIElement("btn_ok", "button", "OK", (10, 10, 50, 30), "dom", 0.99, observed_at=now)],
        )
    )
    inst = InstructionManager()
    rec, _ = inst.ingest_transcript(MockStreamingASR().emit_transcript("Click OK", is_final=True))
    inst.transition(rec.instruction_id, InstructionStatus.AUTHORIZED)

    overlap_detected = False
    active_count = 0
    lock = threading.Lock()

    def dom_exec(cmd, el):  # noqa: ARG001
        nonlocal active_count, overlap_detected
        with lock:
            active_count += 1
            if active_count > 1:
                overlap_detected = True
        time.sleep(0.02)
        with lock:
            active_count -= 1
        return True

    val = CommandValidator(inst, mem)
    safe = ActionSafetyManager()
    execu = SingleActionExecutor(val, safe, mem, dry_run=False, dom_executor=dom_exec)

    results = []
    threads = [
        threading.Thread(
            target=lambda idx=i: results.append(
                execu.execute(
                    StructuredCommand.from_dict(
                        _valid_cmd_dict(
                            command_id=f"c_{idx}",
                            instruction_id=rec.instruction_id,
                            instruction_version=rec.version,
                            target={"role": "button", "name": "OK"},
                            state_version=1,
                        )
                    )
                )
            )
        )
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not overlap_detected
    assert all(r.status == "executed" and r.mechanism == "dom" for r in results)


def test_closed_loop_verifier_never_blindly_retries_side_effects():
    mem = SemanticEnvironmentMemory()
    now = time.perf_counter()
    st = mem.update(PerceptionResult(now, "Files", "File Explorer", "desktop_window", []))
    inst = InstructionManager()
    rec, _ = inst.ingest_transcript(MockStreamingASR().emit_transcript("Delete temp.txt", is_final=True))
    safe = ActionSafetyManager(confirmation_handler=lambda _: True)
    execu = SingleActionExecutor(CommandValidator(inst, mem), safe, mem, dry_run=True)
    verifier = ClosedLoopVerifier(max_safe_retries=2)

    cmd = StructuredCommand.from_dict(
        _valid_cmd_dict(
            command_id="del_1",
            instruction_id=rec.instruction_id,
            instruction_version=rec.version,
            action="delete_file",
            target={"name": "temp.txt"},
            state_version=st.state_version,
            risk_level=RiskLevel.CRITICAL.value,
        )
    )
    # State does not change after delete -> MUST NOT retry blindly; must CHECK_SIDE_EFFECT_FIRST!
    _, ver = verifier.execute_with_recovery(cmd, execu, observe_fn=lambda: mem.get_state())
    assert not ver.verified
    assert ver.attempts == 1
    assert ver.recovery == RecoveryAction.CHECK_SIDE_EFFECT_FIRST
    assert ver.failure_kind == FailureKind.NO_STATE_CHANGE
