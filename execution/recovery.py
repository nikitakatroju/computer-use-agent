"""Closed-loop outcome verification, failure classification, and safe recovery loop."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

from config.policies import SIDE_EFFECT_ACTIONS
from execution.command_schema import StructuredCommand
from execution.controller import ExecutionResult, SingleActionExecutor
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
    attempts: int = 1


class ClosedLoopVerifier:
    """Observes post-action state, classifies failures, and runs safe bounded recovery."""

    def __init__(self, max_safe_retries: int = 2) -> None:
        self.max_safe_retries = max_safe_retries
        self._retry_counts: dict[str, int] = {}
        self.total_verifications = 0
        self.total_verified = 0
        self.total_recoveries_attempted = 0
        self.total_recoveries_succeeded = 0

    def verify(
        self,
        cmd: StructuredCommand,
        exec_result: ExecutionResult,
        before: EnvironmentState,
        after: EnvironmentState,
        custom_check: Callable[[EnvironmentState, EnvironmentState], bool] | None = None,
    ) -> VerificationResult:
        self.total_verifications += 1

        if exec_result.status == "awaiting_confirmation":
            return VerificationResult(
                False, FailureKind.COMMAND_REJECTED, RecoveryAction.ASK_USER, exec_result.reason
            )

        if exec_result.status in {"rejected", "duplicate_blocked"}:
            kind = (
                FailureKind.TARGET_NOT_FOUND
                if "target" in exec_result.reason or "coordinates" in exec_result.reason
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
                self.total_verified += 1
                return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "custom_check_passed")
            if cmd.action in SIDE_EFFECT_ACTIONS:
                return VerificationResult(
                    False,
                    FailureKind.NO_STATE_CHANGE,
                    RecoveryAction.CHECK_SIDE_EFFECT_FIRST,
                    "custom_post_condition_failed_side_effect",
                )
            return self._decide_retry(cmd, FailureKind.NO_STATE_CHANGE, "custom_post_condition_failed")

        # Unexpected error dialog check.
        after_lower = after.active_window.lower()
        if any(k in after_lower for k in ("error", "exception")) and after.active_window != before.active_window:
            return VerificationResult(
                False, FailureKind.UNEXPECTED_DIALOG, RecoveryAction.ASK_USER, "error_dialog_appeared"
            )

        if cmd.action == "wait":
            self.total_verified += 1
            return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "wait_completed")

        changed = (
            after.state_version > before.state_version
            or after.active_window != before.active_window
            or after.url != before.url
        )
        if changed:
            self.total_verified += 1
            return VerificationResult(True, FailureKind.NONE, RecoveryAction.NONE, "state_transition_verified")

        if cmd.action in SIDE_EFFECT_ACTIONS:
            return VerificationResult(
                False,
                FailureKind.NO_STATE_CHANGE,
                RecoveryAction.CHECK_SIDE_EFFECT_FIRST,
                "verify_external_side_effect_before_retry",
            )
        return self._decide_retry(cmd, FailureKind.NO_STATE_CHANGE, "no_observable_state_change")

    def execute_with_recovery(
        self,
        cmd: StructuredCommand,
        executor: SingleActionExecutor,
        observe_fn: Callable[[], EnvironmentState],
        authorized: bool = True,
        custom_check: Callable[[EnvironmentState, EnvironmentState], bool] | None = None,
    ) -> tuple[ExecutionResult, VerificationResult]:
        """Full closed-loop Plan -> Validate -> Execute -> Observe -> Verify -> Safe Recovery."""
        attempts = 0
        current_cmd = cmd
        base_id = cmd.command_id

        while True:
            attempts += 1
            before = executor.memory.get_state()
            exec_res = executor.execute(current_cmd, authorized=authorized)
            after = observe_fn()
            ver = self.verify(current_cmd, exec_res, before, after, custom_check=custom_check)
            ver.attempts = attempts

            if ver.verified:
                if attempts > 1:
                    self.total_recoveries_succeeded += 1
                return exec_res, ver

            # Only retry when policy explicitly says RETRY_SAFE and action is NOT side-effecting.
            if ver.recovery != RecoveryAction.RETRY_SAFE or current_cmd.action in SIDE_EFFECT_ACTIONS:
                return exec_res, ver

            self.total_recoveries_attempted += 1
            # Reuse the freshly captured `after` state rather than polling twice before retry.
            current_cmd = replace(
                current_cmd,
                command_id=f"{base_id}_r{attempts}",
                state_version=after.state_version,
            )

    def _decide_retry(
        self,
        cmd: StructuredCommand,
        kind: FailureKind,
        reason: str,
    ) -> VerificationResult:
        base_key = cmd.command_id.split("_r", 1)[0]
        used = self._retry_counts.get(base_key, 0)
        if used < self.max_safe_retries:
            self._retry_counts[base_key] = used + 1
            return VerificationResult(False, kind, RecoveryAction.RETRY_SAFE, reason)
        return VerificationResult(False, kind, RecoveryAction.ASK_USER, f"retries_exhausted:{reason}")
