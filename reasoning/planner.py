"""Hybrid reasoning engine selecting fast path, cache, or multimodal AI model."""

from __future__ import annotations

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
    path_used: str  # fast_path | cache | ai_model
    raw_json_commands: list[dict[str, Any]] | str
    latency_s: float
    model_calls: int = 0
    tokens_used: int = 0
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
        )
        if fp_cmds is not None:
            self.total_fast_path_calls += 1
            return PlanningResult(
                path_used="fast_path",
                raw_json_commands=fp_cmds,
                latency_s=time.perf_counter() - t0,
                model_calls=0,
            )

        # 2. Fresh state-version-matched cache lookup.
        cache_key = f"{intent.goal}:{intent.raw_text.lower().strip()}:{context.active_window}"
        cached = self.cache.get(cache_key, state_version=context.state_version)
        if cached is not None:
            self.total_cache_hits += 1
            rebound = [
                {
                    **cmd,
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

        # 3. Multimodal AI reasoning path.
        elements_payload = [
            {"id": el.element_id, "role": el.role, "name": el.name, "bounds": list(el.bounds)}
            for el in context.candidate_targets
        ]
        response = self.model.generate_plan_json(
            instruction_id=instruction_id,
            instruction_version=instruction_version,
            instruction_text=intent.raw_text,
            state_version=context.state_version,
            elements=elements_payload,
            events=recent_events or [],
        )
        self.total_model_calls += 1
        return PlanningResult(
            path_used="ai_model",
            raw_json_commands=response.raw_text,
            latency_s=time.perf_counter() - t0,
            model_calls=1,
            tokens_used=response.input_tokens + response.output_tokens,
            metadata={"model": response.model_name},
        )
