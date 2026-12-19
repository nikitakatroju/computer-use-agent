"""Context consistency manager linking spoken instructions to current screen state."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from intelligence.intent import ParsedIntent
from intelligence.semantic_memory import SemanticEnvironmentMemory
from perception.vision import UIElement


@dataclass
class BoundContext:
    """Instruction temporally bound to the active window and candidate UI elements."""

    instruction_id: str
    context_timestamp: float
    state_version: int
    application: str
    active_window: str
    candidate_targets: list[UIElement] = field(default_factory=list)
    context_confidence: float = 0.0
    is_ambiguous: bool = False
    state_age_s: float = 0.0
    recent_interactions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction_id": self.instruction_id,
            "context_timestamp": self.context_timestamp,
            "state_version": self.state_version,
            "application": self.application,
            "active_window": self.active_window,
            "candidate_targets": [
                {
                    "element_id": el.element_id,
                    "role": el.role,
                    "name": el.name,
                    "confidence": el.confidence,
                    "source": el.source,
                }
                for el in self.candidate_targets
            ],
            "context_confidence": round(self.context_confidence, 3),
            "is_ambiguous": self.is_ambiguous,
            "state_age_s": round(self.state_age_s, 4),
        }


class ContextConsistencyManager:
    """Associates timestamped voice intents with fresh, unambiguous UI state."""

    def __init__(self, memory: SemanticEnvironmentMemory) -> None:
        self.memory = memory

    def bind(
        self,
        instruction_id: str,
        intent: ParsedIntent,
        speech_timestamp: float | None = None,
    ) -> BoundContext:
        now = time.perf_counter() if speech_timestamp is None else speech_timestamp
        state = self.memory.get_state()
        state_age = state.age(now)

        role_hint = intent.target_hint.get("role")
        name_hint = intent.target_hint.get("name")
        candidates: list[UIElement] = []

        if role_hint or name_hint:
            candidates = self.memory.find_elements(role=role_hint, name=name_hint, now=now)
        elif intent.goal == "ambiguous_reference":
            candidates = self.memory.find_elements(role="button", now=now)

        is_ambiguous = False
        if intent.needs_clarification:
            is_ambiguous = True
            confidence = min(intent.confidence, 0.49)
        elif role_hint or name_hint:
            if len(candidates) == 1:
                confidence = min(intent.confidence, candidates[0].confidence)
            elif len(candidates) > 1:
                # Ambiguous if top two candidates have close confidence.
                top, second = candidates[0].confidence, candidates[1].confidence
                is_ambiguous = (top - second) < 0.15
                confidence = top * (0.65 if is_ambiguous else 0.90)
            else:
                confidence = 0.30
        else:
            # Non-element action (e.g., scroll, new_tab, open_app).
            confidence = intent.confidence

        # Slight freshness decay when environment snapshot is stale.
        if state_age > 2.0:
            confidence *= 0.7

        return BoundContext(
            instruction_id=instruction_id,
            context_timestamp=now,
            state_version=state.state_version,
            application=state.application,
            active_window=state.active_window,
            candidate_targets=candidates,
            context_confidence=max(0.0, min(1.0, confidence)),
            is_ambiguous=is_ambiguous,
            state_age_s=state_age,
            recent_interactions=self.memory.recent_interactions(limit=5),
        )
