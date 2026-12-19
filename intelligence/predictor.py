"""Predictive preparation enforcing PREDICTED -> PREPARED -> AUTHORIZED -> EXECUTABLE."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class PreparationStage(str, Enum):
    PREDICTED = "PREDICTED"
    PREPARED = "PREPARED"
    AUTHORIZED = "AUTHORIZED"
    EXECUTABLE = "EXECUTABLE"
    DISCARDED = "DISCARDED"


@dataclass
class PreparedPlan:
    """Speculative plan strictly isolated from execution until explicitly authorized."""

    instruction_id: str
    instruction_version: int
    stage: PreparationStage
    draft_commands: list[dict[str, Any]]
    created_at: float = field(default_factory=time.perf_counter)
    context_preloaded: bool = False

    def is_executable(self) -> bool:
        return self.stage == PreparationStage.EXECUTABLE


class PredictivePreparer:
    """Prepares candidate plans from partial speech without ever authorizing execution."""

    def __init__(self) -> None:
        self._plans: dict[str, PreparedPlan] = {}

    def predict(
        self,
        instruction_id: str,
        instruction_version: int,
        draft_commands: list[dict[str, Any]],
    ) -> PreparedPlan:
        plan = PreparedPlan(
            instruction_id=instruction_id,
            instruction_version=instruction_version,
            stage=PreparationStage.PREDICTED,
            draft_commands=list(draft_commands),
        )
        self._plans[instruction_id] = plan
        return plan

    def mark_prepared(self, instruction_id: str) -> PreparedPlan | None:
        plan = self._plans.get(instruction_id)
        if plan is None or plan.stage == PreparationStage.DISCARDED:
            return None
        if plan.stage == PreparationStage.PREDICTED:
            plan.stage = PreparationStage.PREPARED
            plan.context_preloaded = True
        return plan

    def authorize(
        self,
        instruction_id: str,
        instruction_version: int,
        is_final: bool,
        safety_approved: bool,
    ) -> PreparedPlan | None:
        """Promote PREPARED -> AUTHORIZED -> EXECUTABLE only when final and version-matched."""
        plan = self._plans.get(instruction_id)
        if plan is None or plan.stage == PreparationStage.DISCARDED:
            return None
        if not is_final or plan.instruction_version != instruction_version:
            return None
        if plan.stage in {PreparationStage.PREDICTED, PreparationStage.PREPARED}:
            plan.stage = PreparationStage.AUTHORIZED
        if safety_approved and plan.stage == PreparationStage.AUTHORIZED:
            plan.stage = PreparationStage.EXECUTABLE
        return plan

    def discard(self, instruction_id: str) -> None:
        plan = self._plans.get(instruction_id)
        if plan is not None:
            plan.stage = PreparationStage.DISCARDED
            plan.draft_commands.clear()

    def get(self, instruction_id: str) -> PreparedPlan | None:
        return self._plans.get(instruction_id)
