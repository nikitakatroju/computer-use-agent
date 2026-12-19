"""Structured command schema (strict validation using Pydantic if available, stdlib otherwise)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config.policies import ALLOWED_ACTIONS, RiskLevel


class CommandSchemaError(ValueError):
    """Raised when a command object violates the execution schema."""


@dataclass(frozen=True)
class CommandTarget:
    """Preferred semantic locator with optional coordinate fallback."""

    role: str | None = None
    name: str | None = None
    element_id: str | None = None
    x: int | None = None
    y: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CommandTarget":
        if not isinstance(data, dict):
            raise CommandSchemaError("target must be an object")
        role = data.get("role")
        name = data.get("name")
        element_id = data.get("element_id")
        x = data.get("x")
        y = data.get("y")
        if (x is not None and not isinstance(x, int)) or (y is not None and not isinstance(y, int)):
            raise CommandSchemaError("target coordinates x/y must be integers")
        return cls(role=role, name=name, element_id=element_id, x=x, y=y)

    @property
    def is_semantic(self) -> bool:
        return bool(self.role or self.name or self.element_id)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if v is not None}


@dataclass(frozen=True)
class StructuredCommand:
    """Validated machine-readable command accepted by the safety gate & executor."""

    command_id: str
    instruction_id: str
    instruction_version: int
    action: str
    target: CommandTarget
    parameters: dict[str, Any]
    expected_result: str
    state_version: int
    risk_level: RiskLevel
    expected_window: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredCommand":
        if not isinstance(data, dict):
            raise CommandSchemaError("command must be a JSON object")

        required = (
            "command_id",
            "instruction_id",
            "instruction_version",
            "action",
            "target",
            "parameters",
            "expected_result",
            "state_version",
            "risk_level",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise CommandSchemaError(f"missing required fields: {missing}")

        action = str(data["action"])
        if action not in ALLOWED_ACTIONS:
            raise CommandSchemaError(f"unknown or disallowed action: {action!r}")

        if not isinstance(data["command_id"], str) or not data["command_id"].strip():
            raise CommandSchemaError("command_id must be a non-empty string")
        if not isinstance(data["instruction_id"], str) or not data["instruction_id"].strip():
            raise CommandSchemaError("instruction_id must be a non-empty string")
        if not isinstance(data["instruction_version"], int) or data["instruction_version"] < 1:
            raise CommandSchemaError("instruction_version must be an int >= 1")
        if not isinstance(data["state_version"], int) or data["state_version"] < 0:
            raise CommandSchemaError("state_version must be an int >= 0")
        if not isinstance(data["parameters"], dict):
            raise CommandSchemaError("parameters must be an object")
        if not isinstance(data["expected_result"], str):
            raise CommandSchemaError("expected_result must be a string")

        try:
            risk = RiskLevel(str(data["risk_level"]).lower())
        except ValueError as exc:
            raise CommandSchemaError(f"invalid risk_level: {data['risk_level']!r}") from exc

        return cls(
            command_id=data["command_id"],
            instruction_id=data["instruction_id"],
            instruction_version=data["instruction_version"],
            action=action,
            target=CommandTarget.from_dict(data["target"]),
            parameters=dict(data["parameters"]),
            expected_result=data["expected_result"],
            state_version=data["state_version"],
            risk_level=risk,
            expected_window=str(data.get("expected_window", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "instruction_id": self.instruction_id,
            "instruction_version": self.instruction_version,
            "action": self.action,
            "target": self.target.to_dict(),
            "parameters": dict(self.parameters),
            "expected_result": self.expected_result,
            "state_version": self.state_version,
            "risk_level": self.risk_level.value,
            "expected_window": self.expected_window,
        }
