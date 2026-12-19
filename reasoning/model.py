"""Pluggable multimodal reasoning model interface + deterministic mock provider."""

from __future__ import annotations

import itertools
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from config.policies import DEFAULT_ACTION_RISK, RiskLevel


@dataclass
class ModelResponse:
    raw_text: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class ReasoningModelProvider(ABC):
    """Abstract interface allowing multimodal model providers to be swapped/benchmarked."""

    name: str = "base"

    @abstractmethod
    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
    ) -> ModelResponse:
        """Return structured JSON commands (never arbitrary code)."""


class MockReasoningModel(ReasoningModelProvider):
    """Offline structured planner returning schema-valid JSON commands for tests/demos."""

    name = "mock"

    def __init__(self) -> None:
        self._cmd_seq = itertools.count(1)
        self.call_count = 0

    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],  # noqa: ARG002
    ) -> ModelResponse:
        self.call_count += 1
        lower = instruction_text.lower()
        cmds: list[dict[str, Any]] = []

        if "search" in lower and "chrome" in lower:
            query = lower.split("search", 1)[1].replace("for", "", 1).strip(" .")
            cmds = [
                self._cmd(instruction_id, instruction_version, "open_app", {}, {"app": "chrome"}, "Chrome window becomes active", state_version),
                self._cmd(instruction_id, instruction_version, "type_text", {"role": "textbox", "name": "Search"}, {"text": query}, f"Search box contains {query}", state_version),
                self._cmd(instruction_id, instruction_version, "press_key", {}, {"key": "enter"}, "Search results become visible", state_version),
            ]
        elif "delete" in lower:
            cmds = [
                self._cmd(instruction_id, instruction_version, "delete_file", {"role": "file", "name": lower.replace("delete", "").strip()}, {}, "File removed after confirmation", state_version, risk=RiskLevel.CRITICAL.value),
            ]
        elif elements:
            target = elements[0]
            cmds = [
                self._cmd(
                    instruction_id,
                    instruction_version,
                    "click",
                    {"role": target.get("role", "button"), "name": target.get("name", "")},
                    {},
                    f"Target {target.get('name', '')} activated",
                    state_version,
                )
            ]
        else:
            cmds = [
                self._cmd(
                    instruction_id,
                    instruction_version,
                    "wait",
                    {},
                    {"seconds": 0.2},
                    "Environment stabilized",
                    state_version,
                )
            ]

        raw = json.dumps(cmds)
        return ModelResponse(raw_text=raw, model_name="mock-v1", input_tokens=len(lower.split()), output_tokens=len(raw.split()))

    def _cmd(
        self,
        instruction_id: str,
        instruction_version: int,
        action: str,
        target: dict[str, Any],
        parameters: dict[str, Any],
        expected_result: str,
        state_version: int,
        risk: str | None = None,
    ) -> dict[str, Any]:
        return {
            "command_id": f"cmd_ai_{next(self._cmd_seq):04d}",
            "instruction_id": instruction_id,
            "instruction_version": instruction_version,
            "action": action,
            "target": target,
            "parameters": parameters,
            "expected_result": expected_result,
            "state_version": state_version,
            "risk_level": risk or DEFAULT_ACTION_RISK.get(action, RiskLevel.LOW).value,
        }
