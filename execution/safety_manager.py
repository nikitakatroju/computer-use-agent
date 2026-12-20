"""Action safety gate, risk enforcement, interactive confirmation queue, and transaction ledger."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from config.policies import (
    ALLOWED_ACTIONS,
    CONFIRMATION_REQUIRED_ACTIONS,
    DEFAULT_ACTION_RISK,
    SIDE_EFFECT_ACTIONS,
    RiskLevel,
)
from execution.command_schema import StructuredCommand

_RISK_RANK: dict[RiskLevel, int] = {
    RiskLevel.LOW: 1,
    RiskLevel.MEDIUM: 2,
    RiskLevel.HIGH: 3,
    RiskLevel.CRITICAL: 4,
}


def effective_risk_level(cmd: StructuredCommand) -> RiskLevel:
    """Enforce policy minimum risk floor so a model can never downgrade high-risk actions."""
    policy_floor = DEFAULT_ACTION_RISK.get(cmd.action, RiskLevel.HIGH)
    return cmd.risk_level if _RISK_RANK[cmd.risk_level] >= _RISK_RANK[policy_floor] else policy_floor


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
class PendingConfirmation:
    command: StructuredCommand
    reason: str
    created_at: float
    status: str = "pending"  # pending | approved | rejected

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command.command_id,
            "instruction_id": self.command.instruction_id,
            "action": self.command.action,
            "risk_level": self.command.risk_level.value,
            "target": self.command.target.to_dict(),
            "parameters": dict(self.command.parameters),
            "expected_result": self.command.expected_result,
            "reason": self.reason,
            "status": self.status,
            "created_at": self.created_at,
        }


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
    """Final permission, interactive confirmation & transaction gate prior to execution."""

    def __init__(
        self,
        require_confirmation_high_risk: bool = True,
        confirmation_handler: Callable[[StructuredCommand], bool] | None = None,
    ) -> None:
        self.require_confirmation_high_risk = require_confirmation_high_risk
        self.confirmation_handler = confirmation_handler
        self._lock = threading.Lock()
        self._transactions: dict[str, TransactionRecord] = {}
        self._confirmations: dict[str, PendingConfirmation] = {}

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
        eff_risk = effective_risk_level(cmd)
        needs_confirm = (
            cmd.action in CONFIRMATION_REQUIRED_ACTIONS
            or (self.require_confirmation_high_risk and eff_risk in {RiskLevel.HIGH, RiskLevel.CRITICAL})
        )

        if needs_confirm:
            with self._lock:
                existing = self._confirmations.get(cmd.command_id)
                if existing is not None:
                    if existing.status == "approved":
                        return SafetyEvaluation(
                            SafetyDecision.APPROVE,
                            "user_approved_via_queue",
                            requires_confirmation=True,
                            has_side_effect=side_effect,
                        )
                    if existing.status == "rejected":
                        return SafetyEvaluation(
                            SafetyDecision.REJECT,
                            "user_rejected_via_queue",
                            requires_confirmation=True,
                            has_side_effect=side_effect,
                        )

            if self.confirmation_handler is not None and self.confirmation_handler(cmd):
                return SafetyEvaluation(
                    SafetyDecision.APPROVE,
                    "user_confirmed",
                    requires_confirmation=True,
                    has_side_effect=side_effect,
                )

            reason = f"confirmation_required_for_{cmd.action}"
            with self._lock:
                if cmd.command_id not in self._confirmations:
                    self._confirmations[cmd.command_id] = PendingConfirmation(
                        command=cmd,
                        reason=reason,
                        created_at=time.perf_counter(),
                    )
            return SafetyEvaluation(
                SafetyDecision.REQUIRE_CONFIRMATION,
                reason,
                requires_confirmation=True,
                has_side_effect=side_effect,
            )

        return SafetyEvaluation(
            SafetyDecision.APPROVE,
            "policy_approved",
            requires_confirmation=False,
            has_side_effect=side_effect,
        )

    def list_pending_confirmations(self) -> list[PendingConfirmation]:
        with self._lock:
            return [c for c in self._confirmations.values() if c.status == "pending"]

    def approve_confirmation(self, command_id: str) -> StructuredCommand | None:
        with self._lock:
            item = self._confirmations.get(command_id)
            if item is None or item.status != "pending":
                return None
            item.status = "approved"
            return item.command

    def reject_confirmation(self, command_id: str) -> bool:
        with self._lock:
            item = self._confirmations.get(command_id)
            if item is None or item.status != "pending":
                return False
            item.status = "rejected"
            return True

    def cancel_pending_for_instruction(self, instruction_id: str) -> int:
        cancelled = 0
        with self._lock:
            for item in self._confirmations.values():
                if item.command.instruction_id == instruction_id and item.status == "pending":
                    item.status = "rejected"
                    cancelled += 1
        return cancelled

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
        """Prevent duplicate execution of already-started/succeeded/uncertain commands."""
        with self._lock:
            rec = self._transactions.get(command_id)
            return rec is not None and rec.status in {"started", "succeeded", "uncertain"}

    def get_transaction(self, command_id: str) -> TransactionRecord | None:
        with self._lock:
            return self._transactions.get(command_id)
