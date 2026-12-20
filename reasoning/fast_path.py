"""Deterministic fast-path planner avoiding unnecessary multimodal AI calls."""

from __future__ import annotations

import itertools
import secrets
from typing import Any

from config.policies import DEFAULT_ACTION_RISK, RiskLevel
from intelligence.context_manager import BoundContext
from intelligence.intent import ParsedIntent

FAST_PATH_ACTIONS = frozenset(
    {
        "new_tab",
        "go_back",
        "scroll",
        "open_app",
        "navigate_url",
        "create_folder",
        "move_file",
        "delete_file",
        "send_email",
        "click",
    }
)


class FastPathPlanner:
    """Produces validated structured commands directly for unambiguous simple intents."""

    def __init__(self) -> None:
        self._cmd_seq = itertools.count(1)
        self.handled_count = 0

    def try_plan(
        self,
        instruction_id: str,
        instruction_version: int,
        intent: ParsedIntent,
        state_version: int,
        context: BoundContext | None = None,
    ) -> list[dict[str, Any]] | None:
        if intent.is_complex or intent.needs_clarification:
            return None
        if intent.action not in FAST_PATH_ACTIONS:
            return None
        if intent.confidence < 0.85:
            return None

        target: dict[str, Any] = {}
        if intent.action == "click":
            # Require a single unambiguous semantic target from context.
            if context is None or context.is_ambiguous or len(context.candidate_targets) != 1:
                return None
            el = context.candidate_targets[0]
            target = {"role": el.role, "name": el.name, "element_id": el.element_id}
        else:
            if "role" in intent.target_hint:
                target["role"] = intent.target_hint["role"]
            if "name" in intent.target_hint:
                target["name"] = intent.target_hint["name"]

        params = dict(context.resolved_parameters if context is not None else intent.parameters)
        expected_window = context.active_window if context is not None else ""

        self.handled_count += 1
        action = intent.action
        risk = DEFAULT_ACTION_RISK.get(action, RiskLevel.LOW).value
        return [
            {
                "command_id": f"cmd_fp_{next(self._cmd_seq):04d}_{secrets.token_hex(4)}",
                "instruction_id": instruction_id,
                "instruction_version": instruction_version,
                "action": action,
                "target": target,
                "parameters": params,
                "expected_result": f"{intent.goal} completed",
                "state_version": state_version,
                "risk_level": risk,
                "expected_window": expected_window,
            }
        ]
