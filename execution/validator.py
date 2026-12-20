"""Pre-execution command validator checking version freshness, window, and live target validity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from execution.command_schema import StructuredCommand
from intelligence.instruction_manager import InstructionManager
from intelligence.semantic_memory import SemanticEnvironmentMemory
from perception.vision import UIElement

TARGET_REQUIRED_ACTIONS = frozenset({"click", "double_click", "right_click", "move_mouse"})


@dataclass
class ValidationResult:
    valid: bool
    reason: str
    resolved_element: UIElement | None = None
    stale_target: bool = False


class CommandValidator:
    """Validates parsed commands against live instruction version and UI environment."""

    def __init__(
        self,
        instruction_manager: InstructionManager,
        memory: SemanticEnvironmentMemory,
        allow_state_drift: int = 0,
        live_revalidator: Callable[[StructuredCommand], UIElement | None] | None = None,
    ) -> None:
        self.instruction_manager = instruction_manager
        self.memory = memory
        self.allow_state_drift = allow_state_drift
        self.live_revalidator = live_revalidator

    def validate(self, cmd: StructuredCommand) -> ValidationResult:
        # 1. Instruction freshness & cancellation check.
        if not self.instruction_manager.is_version_current(cmd.instruction_id, cmd.instruction_version):
            return ValidationResult(False, "superseded_or_cancelled_instruction")

        state = self.memory.get_state()

        # 2. Expected active window check.
        if cmd.expected_window and state.active_window and cmd.expected_window != state.active_window:
            return ValidationResult(False, "active_window_changed", stale_target=True)

        # 3. State version freshness check.
        drift = abs(state.state_version - cmd.state_version)
        if drift > self.allow_state_drift and cmd.action in TARGET_REQUIRED_ACTIONS:
            return ValidationResult(False, f"stale_state_version_drift_{drift}", stale_target=True)

        # 4. Target existence, identity & coordinate freshness revalidation.
        resolved: UIElement | None = None
        if cmd.target.is_semantic:
            # Optional immediate live re-query before trusting memory.
            if self.live_revalidator is not None:
                resolved = self.live_revalidator(cmd)
            if resolved is None:
                matches = self.memory.find_elements(role=cmd.target.role, name=cmd.target.name)
                if cmd.target.element_id:
                    exact = [m for m in matches if m.element_id == cmd.target.element_id]
                    matches = exact or matches
                if matches:
                    resolved = matches[0]

            if resolved is None and (cmd.action in TARGET_REQUIRED_ACTIONS or cmd.action == "type_text"):
                return ValidationResult(False, "semantic_target_not_found", stale_target=True)

            if resolved is not None and (not resolved.enabled or not resolved.visible):
                return ValidationResult(False, "target_disabled_or_hidden", stale_target=True)

        elif cmd.action in TARGET_REQUIRED_ACTIONS:
            if cmd.target.x is None or cmd.target.y is None:
                return ValidationResult(False, "missing_target_for_pointer_action", stale_target=True)
            # Raw coordinate fallback requires fresh non-invalidated state.
            if not self.memory.are_state_coordinates_fresh() or drift > 0:
                return ValidationResult(False, "stale_raw_coordinates", stale_target=True)

        return ValidationResult(True, "ok", resolved_element=resolved)
