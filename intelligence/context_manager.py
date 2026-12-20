"""Context consistency manager linking spoken instructions to current screen state.

Resolves:
- Direct semantic element targets (role + name)
- Ordinal references ("the second result", "the first link")
- Deictic/anaphoric references ("that button", "that folder", "the downloaded PDF")
- Stale context detection and targeted clarification prompts
"""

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
    resolved_parameters: dict[str, Any] = field(default_factory=dict)
    context_confidence: float = 0.0
    is_ambiguous: bool = False
    clarification_prompt: str = ""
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
            "resolved_parameters": dict(self.resolved_parameters),
            "context_confidence": round(self.context_confidence, 3),
            "is_ambiguous": self.is_ambiguous,
            "clarification_prompt": self.clarification_prompt,
            "state_age_s": round(self.state_age_s, 4),
        }


class ContextConsistencyManager:
    """Associates timestamped voice intents with fresh, unambiguous UI state."""

    def __init__(self, memory: SemanticEnvironmentMemory, max_fresh_age_s: float = 2.0) -> None:
        self.memory = memory
        self.max_fresh_age_s = max_fresh_age_s

    def bind(
        self,
        instruction_id: str,
        intent: ParsedIntent,
        speech_timestamp: float | None = None,
    ) -> BoundContext:
        now = time.perf_counter() if speech_timestamp is None else speech_timestamp
        state = self.memory.get_state()
        state_age = state.age(now)
        recent = self.memory.recent_interactions(limit=10)

        role_hint = intent.target_hint.get("role")
        name_hint = intent.target_hint.get("name")
        ordinal = intent.target_hint.get("ordinal")
        deictic = bool(intent.target_hint.get("deictic", False))

        candidates: list[UIElement] = []
        resolved_params = dict(intent.parameters)
        is_ambiguous = False
        clarification_prompt = ""

        # 1. Resolve anaphoric file/folder parameters using recent interaction history.
        if intent.action == "move_file":
            dst = str(resolved_params.get("destination", "")).lower()
            if "that folder" in dst or dst == "folder":
                for act in recent:
                    if act.get("action") == "create_folder":
                        folder = act.get("outcome", {}).get("folder_name") or act.get("target", {}).get("name")
                        if folder:
                            resolved_params["destination"] = folder
                            break

        # 2. Resolve ordinal references ("the second result", "the first link").
        if ordinal is not None:
            matched = self.memory.find_ordinal(int(ordinal), role=role_hint, now=now)
            if matched is not None:
                candidates = [matched]
                confidence = min(intent.confidence, matched.confidence)
            else:
                confidence = 0.25
                clarification_prompt = f"Could not find item #{ordinal} ({role_hint or 'element'}) on screen."
        # 3. Resolve deictic references ("click that button").
        elif deictic:
            all_matching = self.memory.find_elements(role=role_hint, now=now)
            focused = [e for e in all_matching if e.focused]
            if len(focused) == 1:
                candidates = focused
                confidence = min(0.88, focused[0].confidence)
            elif len(all_matching) == 1:
                candidates = all_matching
                confidence = min(0.85, all_matching[0].confidence)
            elif len(all_matching) > 1:
                candidates = all_matching[:5]
                is_ambiguous = True
                confidence = 0.40
                names = ", ".join(e.name or e.element_id for e in candidates[:4])
                clarification_prompt = (
                    f"Multiple matching {role_hint or 'UI'} elements found ({names}). Which one should I interact with?"
                )
            else:
                confidence = 0.20
                is_ambiguous = True
                clarification_prompt = "Could not identify which on-screen element you meant."
        # 4. Direct semantic element lookup.
        elif role_hint or name_hint:
            candidates = self.memory.find_elements(role=role_hint, name=name_hint, now=now)
            if intent.needs_clarification:
                is_ambiguous = True
                confidence = min(intent.confidence, 0.45)
                clarification_prompt = "Instruction is ambiguous; please clarify the target."
            elif len(candidates) == 1:
                confidence = min(intent.confidence, candidates[0].confidence)
            elif len(candidates) > 1:
                top, second = candidates[0].confidence, candidates[1].confidence
                # Exact name match beats partial substring tie.
                exact = [c for c in candidates if name_hint and c.name.lower() == str(name_hint).lower()]
                if len(exact) == 1:
                    candidates = exact
                    confidence = min(intent.confidence, exact[0].confidence)
                else:
                    is_ambiguous = (top - second) < 0.15
                    confidence = top * (0.60 if is_ambiguous else 0.90)
                    if is_ambiguous:
                        names = ", ".join(c.name for c in candidates[:3])
                        clarification_prompt = f"Multiple targets match '{name_hint}': {names}. Which one?"
            else:
                confidence = 0.30
        else:
            if intent.needs_clarification:
                is_ambiguous = True
                confidence = min(intent.confidence, 0.45)
                clarification_prompt = "Please clarify what action you want me to take."
            else:
                confidence = intent.confidence

        # Apply freshness decay when environment state is stale.
        if state_age > self.max_fresh_age_s:
            confidence *= 0.65

        return BoundContext(
            instruction_id=instruction_id,
            context_timestamp=now,
            state_version=state.state_version,
            application=state.application,
            active_window=state.active_window,
            candidate_targets=candidates,
            resolved_parameters=resolved_params,
            context_confidence=max(0.0, min(1.0, confidence)),
            is_ambiguous=is_ambiguous,
            clarification_prompt=clarification_prompt,
            state_age_s=state_age,
            recent_interactions=recent[:5],
        )
