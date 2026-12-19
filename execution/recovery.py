"""Closed-loop outcome verification, failure classification, and safe recovery planner."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from config.policies import SIDE_EFFECT_ACTIONS
from execution.command_schema import StructuredCommand
from execution.controller import ExecutionResult
from intelligence.environment import EnvironmentState


class FailureKind(str, Enum):
    NONE = "none"
    TARGET_NOT_FOUND = "target_not_found"
    CLICK_MISSED = "click_missed"
    WRONG_WINDOW_ACTIVE = "wrong_window_active"
    NO_STATE_CHANGE = "no_state_change"
    COMMAND_REJECTED = "command_rejected"
    UNEXPECTED_DIALOG = "unexpected_dialog"
    TIMEOUT = "timeout"


class RecoveryAction(str, Enum):
    NONE = "none"
    REOBSERVE = "reobserve"
    RETRY_SAFE = "retry_safe"
    REPLAN = "replan"
    CHECK_SIDE_EFFECT_FIRST = "check_side_effect_first"
    ASK_USER = "ask_user"


@dataclass
class VerificationResult:
    verified: bool
    failure_kind: FailureKind
    recovery: RecoveryAction
    reason: str


class ClosedLoopVerifier:
    """Observes post-action state and picks a safe recovery action on failure."""

    def __init__(self, max_safe_retries: int = 2) -> None:
        self.max_safe_retries = max_safe_retries
        self._retry_counts: dict[str, int] = {}

    def verify(
        self,
        cmd: StructuredCommand,
        exec_result: ExecutionResult,
        before: EnvironmentState,
        after: EnvironmentState,
        custom_check: Callable[[EnvironmentState, EnvironmentState], bool] | None = None,
    ) -> VerificationResult:
        if exec_result.status == "awaiting_confirmation":
            return VerificationResult(
                False, FailureKind.COMMAND_REJECTED, RecoveryAction.ASK_USER, exec_result.reason
            )

        if exec_result.status in {"rejected", "duplicate_blocked"}:
            kind = (
                FailureKind.TARGET_NOT_FOUND
                if "target" in exec_result.reason
                else FailureKind.WRONG_WINDOW_ACTIVE
                if "window" in exec_result.reason
                else FailureKind.COMMAND_REJECTED
            )
            return VerificationResult(False, kind, RecoveryAction.REOBSERVE, exec_result.reason)

        if exec_result.status == "failed":
            if cmd.action in SIDE_EFFECT_ACTIONS:
                # Never blindly retry side-effecting actions!
                return VerificationResult(
                    False,
                    FailureKind.TIMEOUT,
                    RecoveryAction.CHECK_SIDE_EFFECT_FIRST,
                    "side_effect_action_outcome_uncertain",
                )
            return self._decide_retry(cmd, FailureKind.CLICK_MISSED, exec_result.reason)

        # Action executed: verify expected change actually occurred.
        if custom_check is not None:
            if custom_check(before, after):
                return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "custom_check_passed")
            return self._decide_retry(cmd, FailureKind.NO_STATE_CHANGE, "custom_post_condition_failed")

        # Unexpected error/confirmation dialog check.
        after_lower = after.active_window.lower()
        if any(k in after_lower for k in ("error", "exception")) and after.active_window != before.active_window:
            return VerificationResult(
                False, FailureKind.UNEXPECTED_DIALOG, RecoveryAction.ASK_USER, "error_dialog_appeared"
            )

        if cmd.action == "wait":
            return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "wait_completed")

        changed = (
            after.state_version > before.state_version
            or after.active_window != before.active_window
            or after.url != before.url
        )
        if changed:
            return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "state_transition_verified")

        if cmd.action in SIDE_EFFECT_ACTIONS:
            return VerificationResult(
                False,
                FailureKind.NO_STATE_CHANGE,
                RecoveryAction.CHECK_SIDE_EFFECT_FIRST,
                "verify_external_side_effect_before_retry",
            )
        return self._decide_retry(cmd, FailureKind.NO_STATE_CHANGE, "no_observable_state_change")

    def _decide_retry(
        self,
        cmd: StructuredCommand,
        kind: FailureKind,
        reason: str,
    ) -> VerificationResult:
        used = self._retry_counts.get(cmd.command_id, 0)
        if used < self.max_safe_retries:
            self._retry_counts[cmd.command_id] = used + 1
            return VerificationResult(False, kind, RecoveryAction.RETRY_SAFE, reason)
        return VerificationResult(False, kind, RecoveryAction.ASK_USER, f"retries_exhausted:{reason}")
