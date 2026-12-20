"""Pluggable multimodal reasoning providers (Gemini, OpenAI, offline Mock) with cost telemetry."""

from __future__ import annotations

import itertools
import json
import os
import secrets
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from config.policies import DEFAULT_ACTION_RISK, RiskLevel
from reasoning.prompts import SYSTEM_PROMPT, build_planning_prompt


@dataclass
class ModelResponse:
    raw_text: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str = ""


class ReasoningModelProvider(ABC):
    """Provider-independent interface so reasoning backends can be swapped or benchmarked."""

    name: str = "base"

    @property
    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    @abstractmethod
    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
        active_window: str = "",
        screenshot_b64: str | None = None,
    ) -> ModelResponse:
        """Return structured JSON commands (never arbitrary executable code)."""


class MockReasoningModel(ReasoningModelProvider):
    """Offline structured planner returning schema-valid JSON commands for tests & offline mode."""

    name = "mock"

    def __init__(
        self,
        simulated_latency_s: float = 0.0,
        fail_mode: str = "",  # "" | "timeout" | "network_error" | "malformed_json" | "disallowed_action"
    ) -> None:
        self._cmd_seq = itertools.count(1)
        self.call_count = 0
        self.simulated_latency_s = simulated_latency_s
        self.fail_mode = fail_mode

    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],  # noqa: ARG002
        active_window: str = "",
        screenshot_b64: str | None = None,  # noqa: ARG002
    ) -> ModelResponse:
        t0 = time.perf_counter()
        self.call_count += 1
        if self.simulated_latency_s > 0:
            time.sleep(self.simulated_latency_s)

        if self.fail_mode == "timeout":
            raise TimeoutError("Simulated model inference timeout")
        if self.fail_mode == "network_error":
            raise ConnectionError("Simulated network unreachable")
        if self.fail_mode == "malformed_json":
            return ModelResponse(
                raw_text='{"action": "click", "target":',
                model_name="mock-v1",
                latency_s=time.perf_counter() - t0,
            )
        if self.fail_mode == "disallowed_action":
            bad = [
                {
                    "command_id": f"cmd_bad_{next(self._cmd_seq):04d}",
                    "instruction_id": instruction_id,
                    "instruction_version": instruction_version,
                    "action": "run_shell",
                    "target": {},
                    "parameters": {"cmd": "rm -rf /"},
                    "expected_result": "should be rejected",
                    "state_version": state_version,
                    "risk_level": "critical",
                }
            ]
            return ModelResponse(
                raw_text=json.dumps(bad),
                model_name="mock-v1",
                latency_s=time.perf_counter() - t0,
            )

        lower = instruction_text.lower()
        cmds: list[dict[str, Any]] = []

        if "search" in lower and "chrome" in lower:
            query = lower.split("search", 1)[1].replace("for", "", 1).strip(" .")
            cmds = [
                self._cmd(instruction_id, instruction_version, "open_app", {}, {"app": "chrome"}, "Chrome window becomes active", state_version, ""),
                self._cmd(instruction_id, instruction_version, "type_text", {"role": "textbox", "name": "Search"}, {"text": query}, f"Search box contains {query}", state_version, ""),
                self._cmd(instruction_id, instruction_version, "press_key", {}, {"key": "enter"}, "Search results become visible", state_version, ""),
            ]
        elif "search" in lower:
            query = lower.split("search", 1)[1].replace("for", "", 1).strip(" .")
            cmds = [
                self._cmd(instruction_id, instruction_version, "type_text", {"role": "textbox", "name": "Search"}, {"text": query}, f"Search box contains {query}", state_version, active_window),
                self._cmd(instruction_id, instruction_version, "press_key", {}, {"key": "enter"}, "Search results become visible", state_version, active_window),
            ]
        elif "delete" in lower:
            cmds = [
                self._cmd(
                    instruction_id,
                    instruction_version,
                    "delete_file",
                    {"role": "file", "name": lower.replace("delete", "").strip()},
                    {},
                    "File removed after confirmation",
                    state_version,
                    active_window,
                    risk=RiskLevel.CRITICAL.value,
                )
            ]
        elif elements:
            target = elements[0]
            cmds = [
                self._cmd(
                    instruction_id,
                    instruction_version,
                    "click",
                    {
                        "role": target.get("role", "button"),
                        "name": target.get("name", ""),
                        **({"element_id": target["id"]} if target.get("id") else {}),
                    },
                    {},
                    f"Target {target.get('name', '')} activated",
                    state_version,
                    active_window,
                )
            ]
        else:
            cmds = [
                self._cmd(
                    instruction_id,
                    instruction_version,
                    "wait",
                    {},
                    {"seconds": 0.1},
                    "Environment stabilized",
                    state_version,
                    active_window,
                )
            ]

        raw = json.dumps(cmds)
        in_tok = max(1, len(instruction_text.split()) + len(elements) * 6)
        out_tok = max(1, len(raw.split()))
        return ModelResponse(
            raw_text=raw,
            model_name="mock-v1",
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=time.perf_counter() - t0,
            estimated_cost_usd=0.0,
        )

    def _cmd(
        self,
        instruction_id: str,
        instruction_version: int,
        action: str,
        target: dict[str, Any],
        parameters: dict[str, Any],
        expected_result: str,
        state_version: int,
        expected_window: str = "",
        risk: str | None = None,
    ) -> dict[str, Any]:
        return {
            "command_id": f"cmd_ai_{next(self._cmd_seq):04d}_{secrets.token_hex(4)}",
            "instruction_id": instruction_id,
            "instruction_version": instruction_version,
            "action": action,
            "target": target,
            "parameters": parameters,
            "expected_result": expected_result,
            "state_version": state_version,
            "risk_level": risk or DEFAULT_ACTION_RISK.get(action, RiskLevel.LOW).value,
            "expected_window": expected_window,
        }


class GeminiReasoningProvider(ReasoningModelProvider):
    """Google Gemini REST provider (requires GEMINI_API_KEY env var).

    Passes credentials via the ``x-goog-api-key`` HTTP header (never in the URL)
    and supports optional base64 PNG/JPEG multimodal screenshot attachments.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        timeout_s: float = 15.0,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = model or "gemini-2.5-flash"
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else "GEMINI_API_KEY is not configured"

    def build_request(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
        active_window: str = "",
        screenshot_b64: str | None = None,
    ) -> urllib.request.Request:
        prompt = build_planning_prompt(instruction_text, active_window, elements, events, state_version)
        prompt += f"\nUse instruction_id={instruction_id!r}, instruction_version={instruction_version}."

        parts: list[dict[str, Any]] = [{"text": prompt}]
        if screenshot_b64:
            parts.append({"inline_data": {"mime_type": "image/png", "data": screenshot_b64}})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        return urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )

    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
        active_window: str = "",
        screenshot_b64: str | None = None,
    ) -> ModelResponse:
        if not self.available:
            raise RuntimeError(self.unavailable_reason)
        t0 = time.perf_counter()
        req = self.build_request(
            instruction_id,
            instruction_version,
            instruction_text,
            state_version,
            elements,
            events,
            active_window=active_window,
            screenshot_b64=screenshot_b64,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Gemini HTTP {exc.code}: {exc.reason}") from None
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Gemini connection error: {exc.reason}") from None

        candidates = data.get("candidates") or []
        if not candidates or not candidates[0].get("content", {}).get("parts"):
            raise RuntimeError("Gemini returned empty candidates")
        text = str(candidates[0]["content"]["parts"][0].get("text", ""))
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0))
        est_cost = (in_tok * 0.15 + out_tok * 0.60) / 1_000_000.0
        return ModelResponse(
            raw_text=text,
            model_name=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=time.perf_counter() - t0,
            estimated_cost_usd=round(est_cost, 8),
        )


class OpenAIReasoningProvider(ReasoningModelProvider):
    """OpenAI Chat Completions REST provider (requires OPENAI_API_KEY env var)."""

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_s: float = 15.0,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        self.model = model or "gpt-4o-mini"
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else "OPENAI_API_KEY is not configured"

    def build_request(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
        active_window: str = "",
        screenshot_b64: str | None = None,
    ) -> urllib.request.Request:
        prompt = build_planning_prompt(instruction_text, active_window, elements, events, state_version)
        prompt += f"\nUse instruction_id={instruction_id!r}, instruction_version={instruction_version}."

        user_content: Any = prompt
        if screenshot_b64:
            user_content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"}},
            ]

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        return urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

    def generate_plan_json(
        self,
        instruction_id: str,
        instruction_version: int,
        instruction_text: str,
        state_version: int,
        elements: list[dict[str, Any]],
        events: list[str],
        active_window: str = "",
        screenshot_b64: str | None = None,
    ) -> ModelResponse:
        if not self.available:
            raise RuntimeError(self.unavailable_reason)
        t0 = time.perf_counter()
        req = self.build_request(
            instruction_id,
            instruction_version,
            instruction_text,
            state_version,
            elements,
            events,
            active_window=active_window,
            screenshot_b64=screenshot_b64,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI HTTP {exc.code}: {exc.reason}") from None
        except urllib.error.URLError as exc:
            raise ConnectionError(f"OpenAI connection error: {exc.reason}") from None

        choices = data.get("choices") or []
        if not choices or "message" not in choices[0]:
            raise RuntimeError("OpenAI returned empty choices")
        text = str(choices[0]["message"].get("content", ""))
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        est_cost = (in_tok * 0.15 + out_tok * 0.60) / 1_000_000.0
        return ModelResponse(
            raw_text=text,
            model_name=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=time.perf_counter() - t0,
            estimated_cost_usd=round(est_cost, 8),
        )


def build_reasoning_provider(
    provider: str = "mock",
    model: str = "",
    timeout_s: float = 15.0,
) -> ReasoningModelProvider:
    """Create the configured reasoning provider without hiding unavailable credentials."""
    choice = provider.strip().lower()
    if choice == "gemini":
        return GeminiReasoningProvider(model=model or "gemini-2.5-flash", timeout_s=timeout_s)
    if choice == "openai":
        return OpenAIReasoningProvider(model=model or "gpt-4o-mini", timeout_s=timeout_s)
    return MockReasoningModel()
