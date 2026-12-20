"""Strict structured command schema using Pydantic v2 (with stdlib parity fallback).

Rejects unknown actions, extra unexpected fields, malformed types (including bool-as-int),
negative coordinates, unsafe command_id characters, path traversal, unsafe URL schemes,
and recursive shell/code execution parameters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from config.policies import ALLOWED_ACTIONS, RiskLevel

_FORBIDDEN_PARAM_KEYS = frozenset(
    {"shell", "eval", "exec", "python_code", "script", "bash", "powershell", "subprocess", "os_system"}
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_FILESYSTEM_ACTIONS = frozenset({"create_folder", "move_file", "delete_file"})


class CommandSchemaError(ValueError):
    """Raised when a command object violates the execution schema."""


def _check_nested_forbidden_keys(obj: Any) -> None:
    """Recursively reject forbidden code/shell keys anywhere inside parameters."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_PARAM_KEYS:
                raise ValueError(f"forbidden parameter key: {k!r}")
            _check_nested_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_nested_forbidden_keys(item)


def _validate_action_parameters(action: str, params: dict[str, Any]) -> None:
    _check_nested_forbidden_keys(params)

    if action == "navigate_url":
        url = str(params.get("url", "")).strip()
        if url:
            parsed = urlparse(url)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"unsafe or invalid URL scheme for navigate_url: {url!r}")

    if action == "wait":
        secs = params.get("seconds", 0.1)
        if isinstance(secs, bool) or not isinstance(secs, (int, float)) or secs < 0.0 or secs > 30.0:
            raise ValueError(f"wait seconds must be in [0.0, 30.0], got {secs!r}")

    if action in _FILESYSTEM_ACTIONS:
        for key in ("name", "source", "destination", "target", "path"):
            if key in params:
                val = str(params[key])
                # Block path traversal and null bytes.
                if ".." in val or "\x00" in val:
                    raise ValueError(f"unsafe path traversal in parameter {key!r}: {val!r}")


try:
    from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator, model_validator

    PYDANTIC_ACTIVE = True

    class _CommandTargetModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        role: str | None = None
        name: str | None = None
        element_id: str | None = None
        x: StrictInt | None = Field(default=None, ge=0)
        y: StrictInt | None = Field(default=None, ge=0)

    class _StructuredCommandModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        command_id: str = Field(min_length=1, max_length=64)
        instruction_id: str = Field(min_length=1, max_length=64)
        instruction_version: StrictInt = Field(ge=1)
        action: str
        target: _CommandTargetModel
        parameters: dict[str, Any]
        expected_result: str
        state_version: StrictInt = Field(ge=0)
        risk_level: RiskLevel
        expected_window: str = ""
        metadata: dict[str, Any] = Field(default_factory=dict)

        @field_validator("command_id", "instruction_id")
        @classmethod
        def _safe_identifier(cls, value: str) -> str:
            if not value.strip() or not _SAFE_ID_RE.match(value):
                raise ValueError(f"invalid identifier format: {value!r}")
            return value

        @field_validator("action")
        @classmethod
        def _action_allowed(cls, value: str) -> str:
            if value not in ALLOWED_ACTIONS:
                raise ValueError(f"unknown or disallowed action: {value!r}")
            return value

        @model_validator(mode="after")
        def _validate_params_for_action(self) -> "_StructuredCommandModel":
            _validate_action_parameters(self.action, self.parameters)
            return self

except Exception:
    PYDANTIC_ACTIVE = False
    _CommandTargetModel = None  # type: ignore[assignment]
    _StructuredCommandModel = None  # type: ignore[assignment]
    ValidationError = ValueError  # type: ignore[assignment]


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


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
        if PYDANTIC_ACTIVE and _CommandTargetModel is not None:
            try:
                m = _CommandTargetModel.model_validate(data)
                return cls(role=m.role, name=m.name, element_id=m.element_id, x=m.x, y=m.y)
            except Exception as exc:
                raise CommandSchemaError(str(exc)) from exc

        allowed_keys = {"role", "name", "element_id", "x", "y"}
        extra = set(data.keys()) - allowed_keys
        if extra:
            raise CommandSchemaError(f"unexpected target fields: {sorted(extra)}")
        x, y = data.get("x"), data.get("y")
        if (x is not None and (not _is_strict_int(x) or x < 0)) or (
            y is not None and (not _is_strict_int(y) or y < 0)
        ):
            raise CommandSchemaError("target coordinates x/y must be non-negative integers")
        return cls(
            role=data.get("role"),
            name=data.get("name"),
            element_id=data.get("element_id"),
            x=x,
            y=y,
        )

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

        if PYDANTIC_ACTIVE and _StructuredCommandModel is not None:
            try:
                normalized = dict(data)
                if isinstance(normalized.get("risk_level"), str):
                    normalized["risk_level"] = normalized["risk_level"].lower()
                m = _StructuredCommandModel.model_validate(normalized)
                return cls(
                    command_id=m.command_id,
                    instruction_id=m.instruction_id,
                    instruction_version=m.instruction_version,
                    action=m.action,
                    target=CommandTarget(
                        role=m.target.role,
                        name=m.target.name,
                        element_id=m.target.element_id,
                        x=m.target.x,
                        y=m.target.y,
                    ),
                    parameters=dict(m.parameters),
                    expected_result=m.expected_result,
                    state_version=m.state_version,
                    risk_level=m.risk_level,
                    expected_window=m.expected_window,
                    metadata=dict(m.metadata),
                )
            except Exception as exc:
                raise CommandSchemaError(str(exc)) from exc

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

        allowed = set(required) | {"expected_window", "metadata"}
        extra = set(data.keys()) - allowed
        if extra:
            raise CommandSchemaError(f"unexpected fields: {sorted(extra)}")

        action = str(data["action"])
        if action not in ALLOWED_ACTIONS:
            raise CommandSchemaError(f"unknown or disallowed action: {action!r}")
        if not isinstance(data["command_id"], str) or not _SAFE_ID_RE.match(data["command_id"]):
            raise CommandSchemaError("command_id must match safe identifier pattern")
        if not isinstance(data["instruction_id"], str) or not _SAFE_ID_RE.match(data["instruction_id"]):
            raise CommandSchemaError("instruction_id must match safe identifier pattern")
        if not _is_strict_int(data["instruction_version"]) or data["instruction_version"] < 1:
            raise CommandSchemaError("instruction_version must be an int >= 1")
        if not _is_strict_int(data["state_version"]) or data["state_version"] < 0:
            raise CommandSchemaError("state_version must be an int >= 0")
        if not isinstance(data["parameters"], dict):
            raise CommandSchemaError("parameters must be an object")
        try:
            _validate_action_parameters(action, data["parameters"])
        except ValueError as exc:
            raise CommandSchemaError(str(exc)) from exc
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
            metadata=dict(data.get("metadata", {})),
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
