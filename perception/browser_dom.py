"""Playwright-backed browser DOM extraction adapter."""

from __future__ import annotations

import time
from typing import Any

from perception.vision import UIElement


class BrowserDOMExtractor:
    """Extracts interactive DOM elements from an attached Playwright Page."""

    def __init__(self, page: Any = None, max_elements: int = 120) -> None:
        self._page = page
        self.max_elements = max_elements

    @property
    def available(self) -> bool:
        return self._page is not None

    def attach(self, page: Any) -> None:
        self._page = page

    def extract(self) -> tuple[str, list[UIElement]]:
        """Return (url, dom_elements). Safe no-op if no browser page is attached."""
        if self._page is None:
            return "", []
        now = time.perf_counter()
        url = getattr(self._page, "url", "")
        script = """
        (limit) => {
          const selectors = 'a, button, input, select, textarea, [role="button"], [role="link"], [role="textbox"]';
          const nodes = Array.from(document.querySelectorAll(selectors)).slice(0, limit);
          return nodes.map((el, i) => {
            const r = el.getBoundingClientRect();
            const role = el.getAttribute('role') || (
              el.tagName === 'A' ? 'link' :
              el.tagName === 'BUTTON' ? 'button' :
              el.tagName === 'INPUT' ? 'textbox' : el.tagName.toLowerCase()
            );
            const name = (
              el.getAttribute('aria-label') ||
              el.innerText ||
              el.getAttribute('placeholder') ||
              el.value ||
              ''
            ).trim().slice(0, 120);
            return {
              id: `dom_${i}`,
              role,
              name,
              enabled: !el.disabled,
              visible: r.width > 0 && r.height > 0,
              focused: document.activeElement === el,
              bounds: [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)],
            };
          });
        }
        """
        try:
            raw = self._page.evaluate(script, self.max_elements)
        except Exception:
            return url, []
        elements = [
            UIElement(
                element_id=item["id"],
                role=item["role"],
                name=item["name"],
                text=item["name"],
                bounds=tuple(item["bounds"]),
                source="dom",
                confidence=0.99,
                enabled=bool(item["enabled"]),
                visible=bool(item["visible"]),
                focused=bool(item["focused"]),
                actions=["click", "type_text"] if item["role"] == "textbox" else ["click"],
                observed_at=now,
            )
            for item in raw
        ]
        return url, elements
