"""Windows UI Automation / accessibility extraction adapter."""

from __future__ import annotations

import time
from typing import Any

from capture.screen import get_active_window_title
from monitoring.logger import get_logger
from perception.vision import UIElement

logger = get_logger("perception.accessibility")


class AccessibilityExtractor:
    """Extracts structured UI elements via ``pywinauto`` when available."""

    def __init__(self, max_elements: int = 100) -> None:
        self.max_elements = max_elements
        self._available = False
        try:
            import pywinauto  # type: ignore[import-not-found]  # noqa: F401

            self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def extract_active_window(self) -> tuple[str, list[UIElement]]:
        """Return (window_title, extracted_elements). Falls back to title-only if unavailable."""
        title = get_active_window_title()
        if not self._available:
            return title, []

        elements: list[UIElement] = []
        now = time.perf_counter()
        try:
            from pywinauto import Desktop  # type: ignore[import-not-found]

            desktop = Desktop(backend="uia")
            win = desktop.window(active_only=True)
            title = win.window_text() or title
            for idx, ctrl in enumerate(win.descendants()[: self.max_elements]):
                try:
                    info = ctrl.element_info
                    rect = ctrl.rectangle()
                    role = (info.control_type or "element").lower()
                    name = info.name or ""
                    if not name and role in {"pane", "group"}:
                        continue
                    elements.append(
                        UIElement(
                            element_id=f"uia_{idx:03d}",
                            role=role,
                            name=name,
                            text=name,
                            bounds=(rect.left, rect.top, rect.right, rect.bottom),
                            source="accessibility",
                            confidence=0.98,
                            enabled=bool(ctrl.is_enabled()),
                            visible=bool(ctrl.is_visible()),
                            focused=bool(ctrl.has_keyboard_focus()),
                            actions=["click"] if role in {"button", "hyperlink", "menuitem"} else [],
                            observed_at=now,
                        )
                    )
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Accessibility extraction error: %s", exc)
        return title, elements

    def find_element(self, role: str | None = None, name: str | None = None) -> UIElement | None:
        """Re-query active window for a matching semantic locator."""
        _, elements = self.extract_active_window()
        for el in elements:
            role_ok = role is None or el.role.lower() == role.lower()
            name_ok = name is None or name.lower() in el.name.lower()
            if role_ok and name_ok and el.visible:
                return el
        return None
