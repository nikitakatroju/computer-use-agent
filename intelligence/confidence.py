"""Confidence and uncertainty decision manager."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from intelligence.context_manager import BoundContext


class UncertaintyDecision(str, Enum):
    PROCEED = "proceed"
    REUSE_CONTEXT = "reuse_context"
    REFRESH_SCREEN = "refresh_screen"
    REEXTRACT_ACCESSIBILITY = "reextract_accessibility"
    RUN_OCR = "run_ocr"
    INVOKE_MULTIMODAL_AI = "invoke_multimodal_ai"
    ASK_CLARIFICATION = "ask_clarification"


@dataclass
class ConfidenceAssessment:
    decision: UncertaintyDecision
    confidence: float
    reason: str


class ConfidenceManager:
    """Decides whether context is trustworthy enough to act or needs re-observation."""

    def __init__(
        self,
        min_execute_confidence: float = 0.70,
        min_reuse_confidence: float = 0.80,
        max_context_age_s: float = 1.5,
    ) -> None:
        self.min_execute_confidence = min_execute_confidence
        self.min_reuse_confidence = min_reuse_confidence
        self.max_context_age_s = max_context_age_s

    def assess(
        self,
        context: BoundContext,
        requires_target: bool = True,
        window_valid: bool = True,
        has_ocr_available: bool = False,
    ) -> ConfidenceAssessment:
        if not window_valid:
            return ConfidenceAssessment(
                UncertaintyDecision.REFRESH_SCREEN,
                0.0,
                "active_window_changed_since_observation",
            )

        if context.is_ambiguous:
            return ConfidenceAssessment(
                UncertaintyDecision.ASK_CLARIFICATION,
                context.context_confidence,
                "ambiguous_target_reference",
            )

        if context.state_age_s > self.max_context_age_s:
            return ConfidenceAssessment(
                UncertaintyDecision.REFRESH_SCREEN,
                context.context_confidence,
                f"context_stale_{context.state_age_s:.2f}s",
            )

        if requires_target and not context.candidate_targets:
            if has_ocr_available:
                return ConfidenceAssessment(
                    UncertaintyDecision.RUN_OCR,
                    context.context_confidence,
                    "no_semantic_target_found_try_ocr",
                )
            return ConfidenceAssessment(
                UncertaintyDecision.INVOKE_MULTIMODAL_AI,
                context.context_confidence,
                "no_semantic_target_found",
            )

        if context.context_confidence >= self.min_reuse_confidence:
            return ConfidenceAssessment(
                UncertaintyDecision.PROCEED,
                context.context_confidence,
                "high_confidence_fresh_context",
            )

        if context.context_confidence >= self.min_execute_confidence:
            return ConfidenceAssessment(
                UncertaintyDecision.PROCEED,
                context.context_confidence,
                "sufficient_confidence",
            )

        return ConfidenceAssessment(
            UncertaintyDecision.REEXTRACT_ACCESSIBILITY,
            context.context_confidence,
            "confidence_below_threshold",
        )
