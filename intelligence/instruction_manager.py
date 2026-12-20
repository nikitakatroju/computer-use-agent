"""Instruction versioning, lifecycle state machine, interruption & irreversible-action guard."""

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
    """Versioned user instruction with explicit lifecycle & cancellation state."""

    instruction_id: str
    version: int
    text: str
    status: InstructionStatus
    timestamp: float
    cancelled: bool = False
    is_final: bool = False
    cancel_reason: str = ""
    irreversible_in_flight: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_executable(self) -> bool:
        return (
            not self.cancelled
            and self.is_final
            and self.status in {InstructionStatus.AUTHORIZED, InstructionStatus.EXECUTING}
        )


class InstructionManager:
    """Manages instruction versions and prevents obsolete pending plans from executing.

    Irreversible actions that have already started executing are tracked explicitly
    and never misrepresented as automatically undone when an interruption arrives.
    """

    def __init__(self, interruption_detector: InterruptionDetector | None = None) -> None:
        self._lock = threading.Lock()
        self._version_seq = itertools.count(1)
        self._detector = interruption_detector or InterruptionDetector()
        self._records: dict[str, InstructionRecord] = {}
        self._current_version = 0
        self._current_id: str | None = None
        self._in_flight_irreversible: dict[str, str] = {}  # instruction_id -> command_id
        self.cancelled_count = 0
        self.superseded_count = 0
        self.deferred_irreversible_cancellations = 0
        self.last_interruption_latency_s: float = 0.0

    def mark_irreversible_started(self, instruction_id: str, command_id: str) -> None:
        with self._lock:
            self._in_flight_irreversible[instruction_id] = command_id
            rec = self._records.get(instruction_id)
            if rec is not None:
                rec.irreversible_in_flight = True

    def mark_irreversible_finished(self, instruction_id: str) -> None:
        with self._lock:
            self._in_flight_irreversible.pop(instruction_id, None)
            rec = self._records.get(instruction_id)
            if rec is not None:
                rec.irreversible_in_flight = False

    def has_in_flight_irreversible(self, instruction_id: str) -> bool:
        with self._lock:
            return instruction_id in self._in_flight_irreversible

    def cancel_current(self, reason: str = "manual_interrupt") -> tuple[bool, str]:
        """Cancel the current pending instruction. Refuses silent undo of irreversible in-flight work."""
        t0 = time.perf_counter()
        with self._lock:
            if not self._current_id:
                return False, "no_active_instruction"
            current = self._records.get(self._current_id)
            if current is None:
                return False, "no_active_instruction"
            if current.instruction_id in self._in_flight_irreversible:
                # Cancel any *future* pending steps, but honestly report the in-flight side effect.
                current.cancelled = True
                current.cancel_reason = f"{reason}:in_flight_irreversible_cannot_auto_undo"
                self.deferred_irreversible_cancellations += 1
                self.last_interruption_latency_s = time.perf_counter() - t0
                return False, "irreversible_action_in_flight"
            current.status = InstructionStatus.CANCELLED
            current.cancelled = True
            current.cancel_reason = reason
            self.cancelled_count += 1
            self.last_interruption_latency_s = time.perf_counter() - t0
            return True, "cancelled"

    def ingest_transcript(self, segment: TranscriptSegment) -> tuple[InstructionRecord, str]:
        """Process a partial or final transcript segment. Returns (record, signal_kind)."""
        t0 = time.perf_counter()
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
                    if current.instruction_id in self._in_flight_irreversible:
                        current.cancelled = True
                        current.cancel_reason = "cancel_requested_while_irreversible_in_flight"
                        self.deferred_irreversible_cancellations += 1
                    else:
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
                self.last_interruption_latency_s = time.perf_counter() - t0
                return rec, signal.kind

            # Replacement supersedes the previous instruction immediately.
            if signal.kind == "replace" and current is not None and has_active:
                if current.instruction_id in self._in_flight_irreversible:
                    current.cancelled = True
                    current.cancel_reason = f"superseded_after_irreversible_start:{segment.instruction_id}"
                    self.deferred_irreversible_cancellations += 1
                else:
                    current.status = InstructionStatus.SUPERSEDED
                    current.cancelled = True
                    current.cancel_reason = f"superseded_by_{segment.instruction_id}"
                    self.superseded_count += 1
                self.last_interruption_latency_s = time.perf_counter() - t0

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
        """Safety check verifying a command still belongs to the active non-cancelled instruction."""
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
