"""Deterministic fast-path planner avoiding unnecessary multimodal AI calls."""

from __future__ import annotations

import itertools
from typing import Any

from config.policies import DEFAULT_ACTION_RISK, RiskLevel
from intelligence.intent import ParsedIntent

FAST_PATH_ACTIONS = frozenset(
    {
        "new_tab",
        "go_back",
        "scroll",
        "open_app",
        "navigate_url",
        "create_folder",
        "delete_file",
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
    ) -> list[dict[str, Any]] | None:
        if intent.is_complex or intent.needs_clarification:
            return None
        if intent.action not in FAST_PATH_ACTIONS:
            return None
        if intent.confidence < 0.85:
            return None

        self.handled_count += 1
        action = intent.action
        risk = DEFAULT_ACTION_RISK.get(action, RiskLevel.LOW).value
        return [
            {
                "command_id": f"cmd_fp_{next(self._cmd_seq):04d}",
                "instruction_id": instruction_id,
                "instruction_version": instruction_version,
                "action": action,
                "target": dict(intent.target_hint),
                "parameters": dict(intent.parameters),
                "expected_result": f"{intent.goal} completed",
                "state_version": state_version,
                "risk_level": risk,
            }
        ]
