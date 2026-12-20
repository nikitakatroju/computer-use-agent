"""Rule-backed incremental intent extractor ahead of multimodal AI fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_ORDINAL_MAP: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
}


@dataclass
class ParsedIntent:
    """Structured interpretation of a partial or finalized spoken instruction."""

    goal: str
    application: str | None = None
    action: str | None = None
    target_hint: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    confidence: float = 0.0
    needs_clarification: bool = False
    is_complex: bool = False
    is_partial: bool = False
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
            "is_partial": self.is_partial,
        }


class IntentExtractor:
    """Extracts structured intents from partial or final spoken transcripts."""

    def _strip_correction_prefix(self, text: str) -> str:
        # Handle compound interruptions like:
        # "Actually, don't do that. Open the previous page instead."
        cleaned = text.strip()
        cleaned = re.sub(
            r"^(?:actually|wait|no|sorry)[,\s]*(?:don'?t do that|forget that|never\s*mind|cancel that)[.!,;\s]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"^(?:actually|wait|no|ok|okay|please|hey)[,\s]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+instead\.?$", "", cleaned, flags=re.IGNORECASE).strip(" .")
        return cleaned

    def extract(self, text: str, is_partial: bool = False) -> ParsedIntent:
        cleaned = self._strip_correction_prefix(text)
        lower = cleaned.lower()

        if not lower:
            return ParsedIntent(
                goal="unknown",
                confidence=0.0,
                needs_clarification=True,
                is_partial=is_partial,
                raw_text=text,
            )

        # Ordinal UI target references ("open the second result", "click the first button").
        m_ord = re.match(
            r"(?:open|click|select)\s+(?:the\s+)?(first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th)\s+(result|link|button|tab|item)",
            lower,
        )
        if m_ord:
            idx = _ORDINAL_MAP[m_ord.group(1)]
            role = m_ord.group(2)
            return ParsedIntent(
                goal=f"select_ordinal_{role}",
                action="click",
                target_hint={"role": role, "ordinal": idx},
                steps=["click"],
                confidence=0.92,
                is_complex=False,
                is_partial=is_partial,
                raw_text=text,
            )

        # Download PDF / file.
        if re.match(r"download\s+(?:this|the)?\s*(?:pdf|file|document)", lower):
            return ParsedIntent(
                goal="download_file",
                action="click",
                target_hint={"role": "button", "name": "download"},
                steps=["click"],
                confidence=0.88,
                is_complex=False,
                is_partial=is_partial,
                raw_text=text,
            )

        # Move file into folder (including anaphoric "that folder" / "downloaded pdf").
        m_move = re.match(
            r"move\s+(?:the\s+)?(.+?)\s+(?:into|to)\s+(?:the\s+)?(.+)",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_move:
            src = m_move.group(1).strip(" .")
            dst = m_move.group(2).strip(" .")
            return ParsedIntent(
                goal="move_file",
                action="move_file",
                parameters={"source": src, "destination": dst},
                steps=["move_file"],
                confidence=0.88,
                is_complex=False,
                is_partial=is_partial,
                raw_text=text,
            )

        # Deictic reference ("click that button", "open that").
        if re.search(r"\b(that|this|it)\b", lower) and not re.search(
            r"\b(pdf|folder|page|tab|result)\b", lower
        ):
            role = "button" if "button" in lower else None
            return ParsedIntent(
                goal="contextual_reference",
                action="click" if "click" in lower or "press" in lower else None,
                target_hint={"deictic": True, **({"role": role} if role else {})},
                confidence=0.55,
                needs_clarification=False,
                is_complex=True,
                is_partial=is_partial,
                raw_text=text,
            )

        # Open application + search.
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
                is_partial=is_partial,
                raw_text=text,
            )

        # Open application / tab / back / URL / target.
        m = re.match(r"open\s+(?:the\s+)?(.+)", lower)
        if m:
            target = m.group(1).strip()
            if "new tab" in target:
                return ParsedIntent(
                    goal="new_tab",
                    action="new_tab",
                    confidence=0.97,
                    steps=["new_tab"],
                    is_partial=is_partial,
                    raw_text=text,
                )
            if "previous page" in target or target == "back":
                return ParsedIntent(
                    goal="go_back",
                    action="go_back",
                    confidence=0.96,
                    steps=["go_back"],
                    is_partial=is_partial,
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
                        is_partial=is_partial,
                        raw_text=text,
                    )
                return ParsedIntent(
                    goal="open_application",
                    application=target.title(),
                    action="open_app",
                    parameters={"app": target},
                    steps=["open_app"],
                    confidence=0.95,
                    is_partial=is_partial,
                    raw_text=text,
                )
            return ParsedIntent(
                goal="open_target",
                action="click",
                target_hint={"name": target},
                steps=["click"],
                confidence=0.72,
                is_complex=True,
                is_partial=is_partial,
                raw_text=text,
            )

        # Navigate back.
        if lower in {"go back", "back", "navigate back"}:
            return ParsedIntent(
                goal="go_back",
                action="go_back",
                confidence=0.96,
                steps=["go_back"],
                is_partial=is_partial,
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
                is_partial=is_partial,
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
                is_partial=is_partial,
                raw_text=text,
            )
        if "scroll up" in lower:
            return ParsedIntent(
                goal="scroll_up",
                action="scroll",
                parameters={"amount": 5},
                steps=["scroll"],
                confidence=0.97,
                is_partial=is_partial,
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
                is_partial=is_partial,
                raw_text=text,
            )

        # Delete file (critical risk).
        m = re.match(r"delete\s+(?:the\s+)?(?:file\s+)?(.+)", lower)
        if m:
            return ParsedIntent(
                goal="delete_file",
                action="delete_file",
                parameters={"target": m.group(1).strip()},
                steps=["delete_file"],
                confidence=0.90,
                is_partial=is_partial,
                raw_text=text,
            )

        # Send email (critical risk).
        if lower.startswith("send email") or lower.startswith("send an email"):
            return ParsedIntent(
                goal="send_email",
                action="send_email",
                parameters={"instruction": cleaned},
                steps=["send_email"],
                confidence=0.88,
                is_partial=is_partial,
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
                confidence=0.86,
                is_partial=is_partial,
                raw_text=text,
            )

        # Fallback: complex instruction needing AI reasoning.
        return ParsedIntent(
            goal="general_task",
            parameters={"instruction": cleaned},
            confidence=0.60,
            is_complex=True,
            is_partial=is_partial,
            raw_text=text,
        )
