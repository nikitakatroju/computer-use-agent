"""Interruption and replacement detector for spoken instructions."""

from __future__ import annotations

from dataclasses import dataclass

from voice.speech_recognition import TranscriptSegment

CORRECTION_MARKERS = (
    "actually",
    "instead",
    "never mind",
    "nevermind",
    "forget that",
    "don't do that",
    "dont do that",
    "wait no",
    "cancel that",
    "stop",
    "no, ",
)


@dataclass
class InterruptionSignal:
    """Classification of how a new transcript relates to the active instruction."""

    kind: str  # none | cancel | replace | new_independent | partial_update
    reason: str
    supersedes_previous: bool


class InterruptionDetector:
    """Distinguishes partial speech, corrections, cancellations, and replacements."""

    def classify(
        self,
        segment: TranscriptSegment,
        has_active_instruction: bool,
    ) -> InterruptionSignal:
        lower = segment.text.lower().strip()

        if not lower:
            return InterruptionSignal("none", "empty_transcript", False)

        # Pure cancellation commands (high priority even if partial).
        # If the user follows "don't do that." / "forget that." with a replacement sentence,
        # classify as "replace" instead of dropping the new instruction.
        pure_cancel_exact = {"cancel", "stop", "abort", "never mind", "nevermind", "don't do that", "dont do that", "forget that", "cancel that"}
        stripped_punct = lower.rstrip(".!")
        if stripped_punct in pure_cancel_exact:
            return InterruptionSignal("cancel", "explicit_cancel_phrase", True)

        if lower.startswith(("cancel ", "stop ")) and "instead" not in lower and "." not in lower:
            return InterruptionSignal("cancel", "explicit_cancel_phrase", True)

        # Replacement / correction while another instruction is active.
        if has_active_instruction and (
            segment.is_correction or any(m in lower for m in CORRECTION_MARKERS)
        ):
            return InterruptionSignal("replace", "correction_marker_detected", True)

        if not segment.is_final:
            return InterruptionSignal("partial_update", "streaming_partial", False)

        if has_active_instruction:
            return InterruptionSignal("new_independent", "new_final_instruction", False)

        return InterruptionSignal("none", "initial_final_instruction", False)
