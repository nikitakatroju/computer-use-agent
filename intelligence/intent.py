"""Rule-backed intent extractor (fast deterministic layer ahead of LLM fallback)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedIntent:
    """Structured interpretation of a spoken instruction."""

    goal: str
    application: str | None = None
    action: str | None = None
    target_hint: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    confidence: float = 0.0
    needs_clarification: bool = False
    is_complex: bool = False
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "application": self.application,
            "action": self.action,
            "target_hint": self.target_hint,
            "parameters": self.parameters,
            "steps": self.steps,
            "confidence": self.confidence,
            "needs_clarification": self.needs_clarification,
            "is_complex": self.is_complex,
        }


class IntentExtractor:
    """Extracts structured intents from partial or final spoken transcripts."""

    def extract(self, text: str) -> ParsedIntent:
        cleaned = re.sub(
            r"^(?:actually|wait|no|ok|okay|please|hey)[,\s]+",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+instead\.?$", "", cleaned, flags=re.IGNORECASE).strip(" .")
        lower = cleaned.lower()

        if not lower:
            return ParsedIntent(goal="unknown", confidence=0.0, needs_clarification=True, raw_text=text)

        # Ambiguous deictic references ("click that button", "open that").
        if re.search(r"\b(that|this|it)\b", lower) and not re.search(
            r"\b(pdf|folder|page|tab|result)\b", lower
        ):
            return ParsedIntent(
                goal="ambiguous_reference",
                action="click" if "click" in lower else None,
                confidence=0.45,
                needs_clarification=True,
                is_complex=True,
                raw_text=text,
            )

        # Open application + optional search.
        m = re.match(r"open\s+([a-z0-9 ]+?)\s+and\s+search(?:\s+for)?\s+(.+)", lower)
        if m:
            app, query = m.group(1).strip(), m.group(2).strip()
            return ParsedIntent(
                goal="open_and_search",
                application=app.title(),
                action="search",
                parameters={"query": query},
                steps=["open_app", "focus_search", "type_text", "press_key"],
                confidence=0.92,
                is_complex=True,
                raw_text=text,
            )

        # Open application / URL.
        m = re.match(r"open\s+(?:the\s+)?(.+)", lower)
        if m:
            target = m.group(1).strip()
            if "new tab" in target:
                return ParsedIntent(
                    goal="new_tab",
                    action="new_tab",
                    confidence=0.97,
                    steps=["new_tab"],
                    raw_text=text,
                )
            if "previous page" in target or target == "back":
                return ParsedIntent(
                    goal="go_back",
                    action="go_back",
                    confidence=0.96,
                    steps=["go_back"],
                    raw_text=text,
                )
            if target in {"chrome", "google chrome", "edge", "firefox", "notepad", "explorer", "youtube"}:
                if target == "youtube":
                    return ParsedIntent(
                        goal="navigate_url",
                        application="Google Chrome",
                        action="navigate_url",
                        parameters={"url": "https://www.youtube.com"},
                        steps=["navigate_url"],
                        confidence=0.94,
                        raw_text=text,
                    )
                return ParsedIntent(
                    goal="open_application",
                    application=target.title(),
                    action="open_app",
                    parameters={"app": target},
                    steps=["open_app"],
                    confidence=0.95,
                    raw_text=text,
                )
            return ParsedIntent(
                goal="open_target",
                action="click",
                target_hint={"name": target},
                steps=["click"],
                confidence=0.72,
                is_complex=True,
                raw_text=text,
            )

        # Search query.
        m = re.match(r"search(?:\s+for)?\s+(.+)", lower)
        if m:
            return ParsedIntent(
                goal="search",
                action="type_text",
                target_hint={"role": "textbox", "name": "search"},
                parameters={"query": m.group(1).strip()},
                steps=["type_text", "press_key"],
                confidence=0.90,
                is_complex=True,
                raw_text=text,
            )

        # Scroll.
        if "scroll down" in lower or lower == "scroll":
            return ParsedIntent(
                goal="scroll_down",
                action="scroll",
                parameters={"amount": -5},
                steps=["scroll"],
                confidence=0.97,
                raw_text=text,
            )
        if "scroll up" in lower:
            return ParsedIntent(
                goal="scroll_up",
                action="scroll",
                parameters={"amount": 5},
                steps=["scroll"],
                confidence=0.97,
                raw_text=text,
            )

        # Create folder.
        m = re.match(r"create\s+(?:a\s+)?folder\s+(?:named|called)\s+(.+)", cleaned, flags=re.IGNORECASE)
        if m:
            return ParsedIntent(
                goal="create_folder",
                action="create_folder",
                parameters={"name": m.group(1).strip(" .\"'")},
                steps=["create_folder"],
                confidence=0.93,
                raw_text=text,
            )

        # Delete file (high risk).
        m = re.match(r"delete\s+(?:the\s+)?(?:file\s+)?(.+)", lower)
        if m:
            return ParsedIntent(
                goal="delete_file",
                action="delete_file",
                parameters={"target": m.group(1).strip()},
                steps=["delete_file"],
                confidence=0.90,
                raw_text=text,
            )

        # Explicit click by name.
        m = re.match(r"click\s+(?:the\s+|on\s+)?(.+?)(?:\s+button)?$", lower)
        if m:
            return ParsedIntent(
                goal="click_element",
                action="click",
                target_hint={"role": "button", "name": m.group(1).strip()},
                steps=["click"],
                confidence=0.82,
                raw_text=text,
            )

        # Fallback: complex instruction needing AI reasoning.
        return ParsedIntent(
            goal="general_task",
            parameters={"instruction": cleaned},
            confidence=0.60,
            is_complex=True,
            raw_text=text,
        )
