"""Action safety gate, risk enforcement, confirmation checks, and transaction ledger."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from config.policies import (
    ALLOWED_ACTIONS,
    CONFIRMATION_REQUIRED_ACTIONS,
    SIDE_EFFECT_ACTIONS,
    RiskLevel,
)
from execution.command_schema import StructuredCommand


class SafetyDecision(str, Enum):
    APPROVE = "approve"
    REQUIRE_CONFIRMATION = "require_confirmation"
    REJECT = "reject"


@dataclass
class SafetyEvaluation:
    decision: SafetyDecision
    reason: str
    requires_confirmation: bool = False
    has_side_effect: bool = False


@dataclass
class TransactionRecord:
    command_id: str
    instruction_id: str
    action: str
    status: str  # pending | started | succeeded | failed | uncertain | cancelled
    started_at: float
    has_side_effect: bool
    finished_at: float | None = None
    details: dict[str, object] = field(default_factory=dict)


class ActionSafetyManager:
    """Final permission & transaction gate prior to single-executor dispatch."""

    def __init__(
        self,
        require_confirmation_high_risk: bool = True,
        confirmation_handler: Callable[[StructuredCommand], bool] | None = None,
    ) -> None:
        self.require_confirmation_high_risk = require_confirmation_high_risk
        self.confirmation_handler = confirmation_handler
        self._lock = threading.Lock()
        self._transactions: dict[str, TransactionRecord] = {}

    def evaluate(
        self,
        cmd: StructuredCommand,
        authorized: bool = True,
    ) -> SafetyEvaluation:
        if cmd.action not in ALLOWED_ACTIONS:
            return SafetyEvaluation(SafetyDecision.REJECT, "action_not_permitted")

        if not authorized:
            return SafetyEvaluation(SafetyDecision.REJECT, "instruction_not_authorized")

        side_effect = cmd.action in SIDE_EFFECT_ACTIONS
        needs_confirm = (
            cmd.action in CONFIRMATION_REQUIRED_ACTIONS
            or (self.require_confirmation_high_risk and cmd.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL})
        )

        if needs_confirm:
            if self.confirmation_handler is not None and self.confirmation_handler(cmd):
                return SafetyEvaluation(
                    SafetyDecision.APPROVE,
                    "user_confirmed",
                    requires_confirmation=True,
                    has_side_effect=side_effect,
                )
            return SafetyEvaluation(
                SafetyDecision.REQUIRE_CONFIRMATION,
                f"confirmation_required_for_{cmd.action}",
                requires_confirmation=True,
                has_side_effect=side_effect,
            )

        return SafetyEvaluation(
            SafetyDecision.APPROVE,
            "policy_approved",
            requires_confirmation=False,
            has_side_effect=side_effect,
        )

    def begin_transaction(self, cmd: StructuredCommand) -> TransactionRecord:
        with self._lock:
            rec = TransactionRecord(
                command_id=cmd.command_id,
                instruction_id=cmd.instruction_id,
                action=cmd.action,
                status="started",
                started_at=time.perf_counter(),
                has_side_effect=cmd.action in SIDE_EFFECT_ACTIONS,
            )
            self._transactions[cmd.command_id] = rec
            return rec

    def finish_transaction(
        self,
        command_id: str,
        status: str,
        details: dict[str, object] | None = None,
    ) -> None:
        with self._lock:
            rec = self._transactions.get(command_id)
            if rec is not None:
                rec.status = status
                rec.finished_at = time.perf_counter()
                if details:
                    rec.details.update(details)

    def was_potentially_executed(self, command_id: str) -> bool:
        """Prevent duplicate execution of side-effecting commands."""
        with self._lock:
            rec = self._transactions.get(command_id)
            return rec is not None and rec.status in {"started", "succeeded", "uncertain"}

    def get_transaction(self, command_id: str) -> TransactionRecord | None:
        with self._lock:
            return self._transactions.get(command_id)
