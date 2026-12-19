"""Streaming speech recognition interface producing partial and final transcripts."""

from __future__ import annotations

import itertools
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    """Incremental speech-to-text output chunk."""

    instruction_id: str
    text: str
    is_final: bool
    timestamp: float
    confidence: float = 0.95
    is_correction: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "instruction_id": self.instruction_id,
            "text": self.text,
            "is_final": self.is_final,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "is_correction": self.is_correction,
        }


class StreamingASRProvider(ABC):
    """Pluggable interface for streaming speech-to-text providers."""

    @abstractmethod
    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
    ) -> TranscriptSegment:
        """Normalize and emit a transcript segment."""


class MockStreamingASR(StreamingASRProvider):
    """Deterministic streaming ASR simulator for testing partial & corrected speech."""

    def __init__(self) -> None:
        self._seq = itertools.count(1)
        self._active_id: str | None = None

    def next_instruction_id(self) -> str:
        self._active_id = f"inst_{next(self._seq):03d}"
        return self._active_id

    def emit_transcript(
        self,
        text: str,
        is_final: bool = True,
        instruction_id: str | None = None,
        timestamp: float | None = None,
        confidence: float = 0.95,
    ) -> TranscriptSegment:
        iid = instruction_id or self._active_id or self.next_instruction_id()
        lower = text.lower().strip()
        is_correction = any(
            cue in lower
            for cue in ("actually", "instead", "never mind", "nevermind", "cancel", "stop", "no,")
        )
        segment = TranscriptSegment(
            instruction_id=iid,
            text=text.strip(),
            is_final=is_final,
            timestamp=time.perf_counter() if timestamp is None else timestamp,
            confidence=confidence,
            is_correction=is_correction,
        )
        if is_final:
            self._active_id = None
        return segment
