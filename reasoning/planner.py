"""Hybrid reasoning engine selecting fast path, fresh cache, or multimodal AI model."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from intelligence.context_manager import BoundContext
from intelligence.intent import ParsedIntent
from reasoning.cache import ReasoningCache
from reasoning.fast_path import FastPathPlanner
from reasoning.model import MockReasoningModel, ReasoningModelProvider


@dataclass
class PlanningResult:
    path_used: str  # fast_path | cache | ai_model | error | unavailable
    raw_json_commands: list[dict[str, Any]] | str
    latency_s: float
    model_calls: int = 0
    tokens_used: int = 0
    estimated_cost_usd: float = 0.0
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridReasoningEngine:
    """Routes instructions to deterministic fast path first, cache second, AI model last."""

    def __init__(
        self,
        fast_path: FastPathPlanner | None = None,
        cache: ReasoningCache | None = None,
        model: ReasoningModelProvider | None = None,
    ) -> None:
        self.fast_path = fast_path or FastPathPlanner()
        self.cache = cache or ReasoningCache()
        self.model = model or MockReasoningModel()
        self.total_model_calls = 0
        self.total_fast_path_calls = 0
        self.total_cache_hits = 0
        self.total_model_errors = 0
        self.total_tokens = 0
        self.total_estimated_cost_usd = 0.0

    def plan(
        self,
        instruction_id: str,
        instruction_version: int,
        intent: ParsedIntent,
        context: BoundContext,
        recent_events: list[str] | None = None,
    ) -> PlanningResult:
        t0 = time.perf_counter()

        # 1. Deterministic fast path (0 model calls).
        fp_cmds = self.fast_path.try_plan(
            instruction_id=instruction_id,
            instruction_version=instruction_version,
            intent=intent,
            state_version=context.state_version,
            context=context,
        )
        if fp_cmds is not None:
            self.total_fast_path_calls += 1
            return PlanningResult(
                path_used="fast_path",
                raw_json_commands=fp_cmds,
                latency_s=time.perf_counter() - t0,
                model_calls=0,
            )

        # 2. Fresh state-version-matched cache lookup (0 model calls).
        cache_key = f"{intent.goal}:{intent.raw_text.lower().strip()}:{context.active_window}"
        cached = self.cache.get(cache_key, state_version=context.state_version)
        if cached is not None:
            self.total_cache_hits += 1
            rebound = [
                {
                    **cmd,
                    "command_id": f"{cmd['command_id']}_c{instruction_version}",
                    "instruction_id": instruction_id,
                    "instruction_version": instruction_version,
                    "state_version": context.state_version,
                }
                for cmd in cached
            ]
            return PlanningResult(
                path_used="cache",
                raw_json_commands=rebound,
                latency_s=time.perf_counter() - t0,
                model_calls=0,
            )

        # 3. Multimodal AI reasoning path (honest unavailable & error handling).
        if not self.model.available:
            return PlanningResult(
                path_used="unavailable",
                raw_json_commands=[],
                latency_s=time.perf_counter() - t0,
                error=self.model.unavailable_reason,
                metadata={"provider": self.model.name},
            )

        elements_payload = [
            {"id": el.element_id, "role": el.role, "name": el.name, "bounds": list(el.bounds)}
            for el in context.candidate_targets
        ]
        try:
            response = self.model.generate_plan_json(
                instruction_id=instruction_id,
                instruction_version=instruction_version,
                instruction_text=intent.raw_text,
                state_version=context.state_version,
                elements=elements_payload,
                events=recent_events or [],
                active_window=context.active_window,
            )
        except Exception as exc:
            self.total_model_errors += 1
            return PlanningResult(
                path_used="error",
                raw_json_commands=[],
                latency_s=time.perf_counter() - t0,
                model_calls=1,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"provider": self.model.name},
            )

        self.total_model_calls += 1
        tokens = response.input_tokens + response.output_tokens
        self.total_tokens += tokens
        self.total_estimated_cost_usd += response.estimated_cost_usd

        # Cache valid decoded JSON lists tied strictly to current state_version.
        try:
            decoded = json.loads(response.raw_text)
            if isinstance(decoded, list) and decoded and context.context_confidence >= 0.70:
                self.cache.put(
                    cache_key,
                    state_version=context.state_version,
                    value=decoded,
                    confidence=context.context_confidence,
                )
        except Exception:
            pass

        return PlanningResult(
            path_used="ai_model",
            raw_json_commands=response.raw_text,
            latency_s=time.perf_counter() - t0,
            model_calls=1,
            tokens_used=tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            metadata={"model": response.model_name, "provider": self.model.name},
        )
