"""Structured prompts for multimodal reasoning providers."""

from __future__ import annotations

SYSTEM_PROMPT = """You are a real-time computer-use planner.
Output ONLY complete, valid JSON command objects matching the agent command schema.
Never output Python code, shell commands, or explanatory prose inside command JSON.
Prefer semantic element locators (role + name) over raw pixel coordinates.
Always include: command_id, instruction_id, instruction_version, action, target, parameters,
expected_result, state_version, risk_level.
"""


def build_planning_prompt(
    instruction: str,
    active_window: str,
    elements_summary: list[dict],
    recent_events: list[str],
    state_version: int,
) -> str:
    return (
        f"Instruction: {instruction}\n"
        f"Active window: {active_window}\n"
        f"State version: {state_version}\n"
        f"Recent events: {recent_events}\n"
        f"Visible elements: {elements_summary[:25]}\n"
        "Return a JSON array of structured command objects."
    )
