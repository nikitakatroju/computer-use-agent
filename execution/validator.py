"""Pre-execution command validator checking version freshness, window, and target validity."""

from __future__ import annotations

from dataclasses import dataclass

from execution.command_schema import StructuredCommand
from intelligence.instruction_manager import InstructionManager
from intelligence.semantic_memory import SemanticEnvironmentMemory
from perception.vision import UIElement

TARGET_REQUIRED_ACTIONS = frozenset({"click", "double_click", "right_click"})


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
    ) -> None:
        self.instruction_manager = instruction_manager
        self.memory = memory
        self.allow_state_drift = allow_state_drift

    def validate(self, cmd: StructuredCommand) -> ValidationResult:
        # 1. Instruction freshness & cancellation check.
        if not self.instruction_manager.is_version_current(cmd.instruction_id, cmd.instruction_version):
            return ValidationResult(False, "superseded_or_cancelled_instruction")

        state = self.memory.get_state()

        # 2. Expected active window check.
        if cmd.expected_window and cmd.expected_window != state.active_window:
            return ValidationResult(False, "active_window_changed", stale_target=True)

        # 3. State version freshness check.
        drift = abs(state.state_version - cmd.state_version)
        if drift > self.allow_state_drift and cmd.action in TARGET_REQUIRED_ACTIONS:
            return ValidationResult(False, f"stale_state_version_drift_{drift}", stale_target=True)

        # 4. Target existence & identity revalidation.
        resolved: UIElement | None = None
        if cmd.target.is_semantic:
            matches = self.memory.find_elements(role=cmd.target.role, name=cmd.target.name)
            if cmd.target.element_id:
                matches = [m for m in matches if m.element_id == cmd.target.element_id] or matches
            if matches:
                resolved = matches[0]
            elif cmd.action in TARGET_REQUIRED_ACTIONS:
                return ValidationResult(False, "semantic_target_not_found", stale_target=True)
        elif cmd.action in TARGET_REQUIRED_ACTIONS and (cmd.target.x is None or cmd.target.y is None):
            return ValidationResult(False, "missing_target_for_pointer_action", stale_target=True)

        return ValidationResult(True, "ok", resolved_element=resolved)
