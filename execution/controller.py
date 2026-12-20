"""Single coordinated action executor (one mutex-serialized mouse/keyboard/API owner)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from config.policies import ALLOWED_ACTIONS, SIDE_EFFECT_ACTIONS
from execution.command_schema import StructuredCommand
from execution.safety_manager import ActionSafetyManager, SafetyDecision
from execution.validator import CommandValidator
from intelligence.semantic_memory import SemanticEnvironmentMemory
from monitoring.logger import get_logger
from perception.vision import UIElement

logger = get_logger("execution.controller")


@dataclass
class ExecutionResult:
    command_id: str
    action: str
    status: str  # executed | dry_run | rejected | awaiting_confirmation | failed | duplicate_blocked
    reason: str
    latency_s: float
    mechanism: str = "none"  # dom | accessibility | coordinates | dry_run
    target_bounds: tuple[int, int, int, int] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "action": self.action,
            "status": self.status,
            "reason": self.reason,
            "latency_s": round(self.latency_s, 6),
            "mechanism": self.mechanism,
            "target_bounds": list(self.target_bounds) if self.target_bounds else None,
            "details": dict(self.details),
        }


class SingleActionExecutor:
    """Guarantees only one serialized worker can drive keyboard/mouse/UI APIs at a time.

    Execution preference order:
      1. Browser DOM handler (Playwright) when target source == 'dom'
      2. Windows UI Automation handler (pywinauto) when target source == 'accessibility'
      3. Controlled PyAutoGUI fallback
    """

    def __init__(
        self,
        validator: CommandValidator,
        safety_manager: ActionSafetyManager,
        memory: SemanticEnvironmentMemory,
        dry_run: bool = True,
        dom_executor: Callable[[StructuredCommand, UIElement | None], bool] | None = None,
        uia_executor: Callable[[StructuredCommand, UIElement | None], bool] | None = None,
    ) -> None:
        self.validator = validator
        self.safety_manager = safety_manager
        self.memory = memory
        self.dry_run = dry_run
        self.dom_executor = dom_executor
        self.uia_executor = uia_executor
        self._exec_lock = threading.Lock()
        self.executed_log: list[ExecutionResult] = []
        self._pyautogui = self._try_import_pyautogui()

    @staticmethod
    def _try_import_pyautogui() -> Any:
        try:
            import pyautogui  # type: ignore[import-not-found]

            pyautogui.FAILSAFE = True
            return pyautogui
        except Exception:
            return None

    def execute(
        self,
        cmd: StructuredCommand,
        authorized: bool = True,
    ) -> ExecutionResult:
        """Validate, safety-check, revalidate target, and execute under exclusive lock."""
        t0 = time.perf_counter()

        # Hard serialize all actions — never allow concurrent mouse/keyboard writes.
        with self._exec_lock:
            if cmd.action not in ALLOWED_ACTIONS:
                return self._record(cmd, "rejected", "disallowed_action", t0)

            # Prevent duplicate execution of already-started commands.
            if self.safety_manager.was_potentially_executed(cmd.command_id):
                return self._record(cmd, "duplicate_blocked", "transaction_already_started", t0)

            # Immediate pre-execution target + instruction version revalidation.
            validation = self.validator.validate(cmd)
            if not validation.valid:
                return self._record(cmd, "rejected", validation.reason, t0)

            # Safety & confirmation gate.
            safety = self.safety_manager.evaluate(cmd, authorized=authorized)
            if safety.decision == SafetyDecision.REJECT:
                return self._record(cmd, "rejected", safety.reason, t0)
            if safety.decision == SafetyDecision.REQUIRE_CONFIRMATION:
                return self._record(cmd, "awaiting_confirmation", safety.reason, t0)

            is_side_effect = cmd.action in SIDE_EFFECT_ACTIONS
            self.safety_manager.begin_transaction(cmd)
            if is_side_effect:
                self.validator.instruction_manager.mark_irreversible_started(
                    cmd.instruction_id, cmd.command_id
                )

            resolved: UIElement | None = validation.resolved_element
            mechanism = "dry_run" if self.dry_run else self._select_mechanism(resolved)

            try:
                if not self.dry_run:
                    mechanism = self._dispatch_os_action(cmd, resolved)
                status = "dry_run" if self.dry_run else "executed"
                self.safety_manager.finish_transaction(cmd.command_id, "succeeded")
                result = self._record(
                    cmd,
                    status,
                    "ok",
                    t0,
                    mechanism=mechanism,
                    target_bounds=resolved.bounds if resolved else None,
                )
            except Exception as exc:
                self.safety_manager.finish_transaction(cmd.command_id, "uncertain", {"error": str(exc)})
                result = self._record(cmd, "failed", str(exc), t0, mechanism=mechanism)
            finally:
                if is_side_effect:
                    self.validator.instruction_manager.mark_irreversible_finished(cmd.instruction_id)

            outcome_meta: dict[str, Any] = {"reason": result.reason, "mechanism": result.mechanism}
            if cmd.action == "create_folder" and "name" in cmd.parameters:
                outcome_meta["folder_name"] = cmd.parameters["name"]

            self.memory.record_interaction(
                action=cmd.action,
                status=result.status,
                instruction_id=cmd.instruction_id,
                instruction_version=cmd.instruction_version,
                command_id=cmd.command_id,
                target=cmd.target.to_dict(),
                outcome=outcome_meta,
            )
            return result

    @staticmethod
    def _select_mechanism(resolved: UIElement | None) -> str:
        if resolved is None:
            return "coordinates"
        if resolved.source == "dom":
            return "dom"
        if resolved.source == "accessibility":
            return "accessibility"
        return "coordinates"

    def _dispatch_os_action(self, cmd: StructuredCommand, resolved: UIElement | None) -> str:
        # 1. Prefer Browser DOM handler when available.
        if resolved is not None and resolved.source == "dom" and self.dom_executor is not None:
            if self.dom_executor(cmd, resolved):
                return "dom"

        # 2. Prefer Windows UI Automation handler when available.
        if resolved is not None and resolved.source == "accessibility" and self.uia_executor is not None:
            if self.uia_executor(cmd, resolved):
                return "accessibility"

        # 3. Controlled PyAutoGUI fallback.
        if self._pyautogui is None:
            raise RuntimeError("pyautogui not installed; run with EXECUTOR_DRY_RUN=true or install pyautogui")
        pg = self._pyautogui
        if cmd.action in {"click", "double_click", "right_click"}:
            x, y = resolved.center if resolved is not None else (cmd.target.x, cmd.target.y)
            if x is None or y is None:
                raise RuntimeError("no coordinates resolved for pointer action")
            if cmd.action == "click":
                pg.click(x, y)
            elif cmd.action == "double_click":
                pg.doubleClick(x, y)
            else:
                pg.rightClick(x, y)
        elif cmd.action == "type_text":
            pg.write(str(cmd.parameters.get("text", cmd.parameters.get("query", ""))))
        elif cmd.action == "press_key":
            pg.press(str(cmd.parameters.get("key", "enter")))
        elif cmd.action == "hotkey":
            keys = cmd.parameters.get("keys", [])
            if keys:
                pg.hotkey(*keys)
        elif cmd.action == "scroll":
            pg.scroll(int(cmd.parameters.get("amount", -5)))
        elif cmd.action == "move_mouse":
            x, y = resolved.center if resolved is not None else (cmd.target.x, cmd.target.y)
            pg.moveTo(x, y)
        elif cmd.action == "wait":
            time.sleep(float(cmd.parameters.get("seconds", 0.1)))
        elif cmd.action == "new_tab":
            pg.hotkey("ctrl", "t")
        elif cmd.action == "close_tab":
            pg.hotkey("ctrl", "w")
        elif cmd.action == "go_back":
            pg.hotkey("alt", "left")
        else:
            raise NotImplementedError(
                f"Live OS execution handler is not implemented for action={cmd.action!r}; "
                "attach a DOM/UIA executor or run in dry_run=True"
            )
        return "coordinates"

    def _record(
        self,
        cmd: StructuredCommand,
        status: str,
        reason: str,
        t0: float,
        mechanism: str = "none",
        target_bounds: tuple[int, int, int, int] | None = None,
    ) -> ExecutionResult:
        res = ExecutionResult(
            command_id=cmd.command_id,
            action=cmd.action,
            status=status,
            reason=reason,
            latency_s=time.perf_counter() - t0,
            mechanism=mechanism,
            target_bounds=target_bounds,
        )
        self.executed_log.append(res)
        return res
