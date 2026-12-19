"""Instruction versioning, lifecycle state machine, and safe cancellation."""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

from voice.interruption import InterruptionDetector
from voice.speech_recognition import TranscriptSegment


class InstructionStatus(str, Enum):
    RECEIVED = "RECEIVED"
    PARTIAL = "PARTIAL"
    FINALIZED = "FINALIZED"
    UNDERSTOOD = "UNDERSTOOD"
    PLANNING = "PLANNING"
    AUTHORIZED = "AUTHORIZED"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"


@dataclass
class InstructionRecord:
    """Versioned user instruction with explicit lifecycle & cancellation flag."""

    instruction_id: str
    version: int
    text: str
    status: InstructionStatus
    timestamp: float
    cancelled: bool = False
    is_final: bool = False
    cancel_reason: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_executable(self) -> bool:
        return (
            not self.cancelled
            and self.is_final
            and self.status in {InstructionStatus.AUTHORIZED, InstructionStatus.EXECUTING}
        )


class InstructionManager:
    """Manages instruction versions and guarantees superseded plans cannot execute."""

    def __init__(self, interruption_detector: InterruptionDetector | None = None) -> None:
        self._lock = threading.Lock()
        self._version_seq = itertools.count(1)
        self._detector = interruption_detector or InterruptionDetector()
        self._records: dict[str, InstructionRecord] = {}
        self._current_version = 0
        self._current_id: str | None = None
        self.cancelled_count = 0
        self.superseded_count = 0

    def ingest_transcript(self, segment: TranscriptSegment) -> tuple[InstructionRecord, str]:
        """Process a partial or final transcript segment. Returns (record, signal_kind)."""
        with self._lock:
            current = self._records.get(self._current_id) if self._current_id else None
            has_active = current is not None and current.status not in {
                InstructionStatus.COMPLETED,
                InstructionStatus.CANCELLED,
                InstructionStatus.SUPERSEDED,
                InstructionStatus.FAILED,
            }

            signal = self._detector.classify(segment, has_active_instruction=has_active)

            # Pure cancellation.
            if signal.kind == "cancel":
                if current is not None and has_active:
                    current.status = InstructionStatus.CANCELLED
                    current.cancelled = True
                    current.cancel_reason = signal.reason
                    self.cancelled_count += 1
                version = next(self._version_seq)
                rec = InstructionRecord(
                    instruction_id=segment.instruction_id,
                    version=version,
                    text=segment.text,
                    status=InstructionStatus.CANCELLED,
                    timestamp=segment.timestamp,
                    cancelled=True,
                    is_final=segment.is_final,
                    cancel_reason="explicit_cancel",
                )
                self._records[rec.instruction_id] = rec
                self._current_id = rec.instruction_id
                self._current_version = version
                return rec, signal.kind

            # Replacement supersedes the previous instruction immediately.
            if signal.kind == "replace" and current is not None and has_active:
                current.status = InstructionStatus.SUPERSEDED
                current.cancelled = True
                current.cancel_reason = f"superseded_by_{segment.instruction_id}"
                self.superseded_count += 1

            # Update existing partial if same instruction_id.
            if (
                current is not None
                and current.instruction_id == segment.instruction_id
                and not current.cancelled
            ):
                current.text = segment.text
                current.is_final = segment.is_final
                current.timestamp = segment.timestamp
                current.status = (
                    InstructionStatus.FINALIZED if segment.is_final else InstructionStatus.PARTIAL
                )
                return current, signal.kind

            # New instruction version.
            version = next(self._version_seq)
            rec = InstructionRecord(
                instruction_id=segment.instruction_id,
                version=version,
                text=segment.text,
                status=InstructionStatus.FINALIZED if segment.is_final else InstructionStatus.PARTIAL,
                timestamp=segment.timestamp,
                is_final=segment.is_final,
            )
            self._records[rec.instruction_id] = rec
            self._current_id = rec.instruction_id
            self._current_version = version
            return rec, signal.kind

    def transition(self, instruction_id: str, new_status: InstructionStatus) -> bool:
        """Advance lifecycle state if instruction has not been cancelled/superseded."""
        with self._lock:
            rec = self._records.get(instruction_id)
            if rec is None or rec.cancelled:
                return False
            rec.status = new_status
            if new_status == InstructionStatus.CANCELLED:
                rec.cancelled = True
                self.cancelled_count += 1
            return True

    def is_version_current(self, instruction_id: str, version: int) -> bool:
        """Safety check verifying a command still belongs to the active instruction."""
        with self._lock:
            rec = self._records.get(instruction_id)
            if rec is None or rec.cancelled:
                return False
            if rec.status in {InstructionStatus.CANCELLED, InstructionStatus.SUPERSEDED}:
                return False
            return rec.version == version and version == self._current_version

    def get_current(self) -> InstructionRecord | None:
        with self._lock:
            return self._records.get(self._current_id) if self._current_id else None

    def get(self, instruction_id: str) -> InstructionRecord | None:
        with self._lock:
            return self._records.get(instruction_id)
