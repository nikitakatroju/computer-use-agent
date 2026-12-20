"""Unit tests for Subsystems 1 (audio/VAD/ASR), 4 (memory), and 6 (intent/instructions)."""

from __future__ import annotations

import time

from capture.audio import SyntheticAudioSource
from intelligence.instruction_manager import InstructionManager, InstructionStatus
from intelligence.intent import IntentExtractor
from intelligence.semantic_memory import SemanticEnvironmentMemory
from perception.vision import PerceptionResult, UIElement
from storage.database import SQLiteDatabase
from storage.memory_repository import MemoryRepository
from voice.interruption import InterruptionDetector
from voice.speech_recognition import DeepgramStreamingASR, MockStreamingASR, OpenAIWhisperASR
from voice.vad import VoiceActivityDetector


def test_semantic_memory_relationships_ordinals_and_invalidation():
    db = SQLiteDatabase(":memory:")
    mem = SemanticEnvironmentMemory(repository=MemoryRepository(db), element_ttl_s=2.0, coord_ttl_s=0.5)
    now = time.perf_counter()
    elems = [
        UIElement("panel", "group", "Results", (0, 0, 800, 600), "dom", 0.99, observed_at=now),
        UIElement("r2", "link", "Second Result", (100, 260, 500, 290), "dom", 0.98, parent_id="panel", observed_at=now),
        UIElement("r1", "link", "First Result", (100, 180, 500, 210), "dom", 0.98, parent_id="panel", observed_at=now),
    ]
    st1 = mem.update(PerceptionResult(now, "Chrome - Search", "Google Chrome", "browser_page", elems, "https://example.com"))
    assert st1.state_version == 1
    assert len(mem.get_children("panel")) == 2
    assert mem.get_parent("r1") is not None and mem.get_parent("r1").element_id == "panel"

    # Visual reading order puts r1 (y=180) first and r2 (y=260) second.
    second = mem.find_ordinal(2, role="result", now=now)
    assert second is not None and second.element_id == "r2"

    # Non-destructive coordinate invalidation marks coordinates stale and bumps state version.
    assert mem.are_coordinates_fresh(elems[1], now=now)
    mem.invalidate_coordinates()
    assert mem.get_state().state_version == 2
    assert not mem.are_coordinates_fresh(elems[1], now=time.perf_counter())

    summary = mem.memory_summary()
    assert "Google Chrome" in summary["persistent"]["known_applications"]
    db.close()


def test_audio_vad_to_streaming_asr_pipeline():
    src = SyntheticAudioSource()
    vad = VoiceActivityDetector(backend="energy", silence_chunks_to_end=3)
    asr = MockStreamingASR()
    asr.queue_utterance("Open Chrome and search Python")

    # Initial silence -> no segments.
    ev0 = vad.process(src.make_silence(1.0))
    assert ev0.state == "silence"
    assert asr.feed_audio(src.make_silence(1.0), ev0) == []

    # Speech onset -> partial transcript emitted.
    tone = src.make_speech_tone(timestamp=1.1)
    ev1 = vad.process(tone)
    assert ev1.state == "speech_start"
    segs_partial = asr.feed_audio(tone, ev1)
    assert len(segs_partial) == 1 and not segs_partial[0].is_final

    # 3 consecutive silent chunks -> speech_end -> final transcript emitted.
    final_segs = []
    for i in range(3):
        sc = src.make_silence(1.2 + i * 0.03)
        ev = vad.process(sc)
        final_segs.extend(asr.feed_audio(sc, ev))
    assert len(final_segs) == 1 and final_segs[0].is_final
    assert final_segs[0].text == "Open Chrome and search Python"


def test_external_asr_providers_report_unavailable_without_keys(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dg = DeepgramStreamingASR()
    wh = OpenAIWhisperASR()
    assert not dg.available and "DEEPGRAM_API_KEY" in dg.unavailable_reason
    assert not wh.available and "OPENAI_API_KEY" in wh.unavailable_reason


def test_intent_extractor_handles_blueprint_utterances():
    ext = IntentExtractor()
    i1 = ext.extract("Open the second result.")
    assert i1.action == "click" and i1.target_hint == {"role": "result", "ordinal": 2}

    i2 = ext.extract("Download this PDF.")
    assert i2.action == "click" and i2.target_hint["name"] == "download"

    i3 = ext.extract("Create a folder named Research.")
    assert i3.action == "create_folder" and i3.parameters["name"] == "Research"

    i4 = ext.extract("Move the downloaded PDF into that folder.")
    assert i4.action == "move_file" and i4.parameters["destination"] == "that folder"

    i5 = ext.extract("Actually, don't do that. Open the previous page instead.")
    assert i5.action == "go_back"


def test_interruption_and_irreversible_in_flight_guard():
    det = InterruptionDetector()
    asr = MockStreamingASR()
    mgr = InstructionManager(det)

    s1 = asr.emit_transcript("Open Chrome and search Python", is_final=False)
    r1, _ = mgr.ingest_transcript(s1)
    assert r1.version == 1

    # Interruption supersedes v1.
    s2 = asr.emit_transcript("Actually, don't do that. Open the previous page instead.", is_final=True, instruction_id=asr.next_instruction_id())
    r2, sig = mgr.ingest_transcript(s2)
    assert sig == "replace"
    assert r2.version == 2
    assert mgr.get(r1.instruction_id).status == InstructionStatus.SUPERSEDED
    assert not mgr.is_version_current(r1.instruction_id, r1.version)
    assert mgr.is_version_current(r2.instruction_id, r2.version)

    # Irreversible action in-flight must not pretend to auto-undo.
    mgr.mark_irreversible_started(r2.instruction_id, "cmd_del_1")
    ok, detail = mgr.cancel_current("user_stop")
    assert not ok and detail == "irreversible_action_in_flight"
    assert mgr.deferred_irreversible_cancellations == 1
    mgr.mark_irreversible_finished(r2.instruction_id)
