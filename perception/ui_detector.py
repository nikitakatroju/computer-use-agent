"""Unified UI detector merging accessibility, browser DOM, and OCR fallback."""

from __future__ import annotations

import time

from capture.frame_buffer import ScreenFrame
from perception.accessibility import AccessibilityExtractor
from perception.browser_dom import BrowserDOMExtractor
from perception.ocr import OCRExtractor
from perception.vision import PerceptionResult, UIElement


def _infer_application(window_title: str) -> str:
    lower = window_title.lower()
    if "chrome" in lower:
        return "Google Chrome"
    if "edge" in lower:
        return "Microsoft Edge"
    if "firefox" in lower:
        return "Mozilla Firefox"
    if "explorer" in lower or "file explorer" in lower:
        return "File Explorer"
    if "code" in lower or "antigravity" in lower:
        return "IDE"
    if "notepad" in lower:
        return "Notepad"
    return window_title.split("-")[-1].strip() if "-" in window_title else (window_title or "Desktop")


class UnifiedUIDetector:
    """Combines semantic extraction sources in reliability order: DOM -> UIA -> OCR."""

    def __init__(
        self,
        accessibility: AccessibilityExtractor | None = None,
        browser_dom: BrowserDOMExtractor | None = None,
        ocr: OCRExtractor | None = None,
    ) -> None:
        self.accessibility = accessibility or AccessibilityExtractor()
        self.browser_dom = browser_dom or BrowserDOMExtractor()
        self.ocr = ocr or OCRExtractor()

    def inspect(
        self,
        frame: ScreenFrame | None = None,
        state_version: int = 0,
        use_ocr_fallback: bool = True,
    ) -> PerceptionResult:
        sources: list[str] = []
        elements: list[UIElement] = []
        window_title = frame.active_window if frame else ""
        url = ""

        # 1. Browser DOM (highest precision when available).
        if self.browser_dom.available:
            url, dom_elements = self.browser_dom.extract()
            if dom_elements:
                elements.extend(dom_elements)
                sources.append("dom")

        # 2. Windows UI Automation.
        uia_title, uia_elements = self.accessibility.extract_active_window()
        if uia_title and not window_title:
            window_title = uia_title
        if uia_elements:
            elements.extend(uia_elements)
            sources.append("accessibility")

        # 3. OCR fallback only when structured sources yield nothing.
        if use_ocr_fallback and not elements and frame is not None and self.ocr.available:
            ocr_elements = self.ocr.extract(frame.image, width=frame.width, height=frame.height)
            if ocr_elements:
                elements.extend(ocr_elements)
                sources.append("ocr")

        # 4. Synthetic element hints if attached to frame metadata (tests/benchmarks).
        if frame is not None and frame.metadata.get("elements"):
            for raw in frame.metadata["elements"]:
                if isinstance(raw, UIElement):
                    elements.append(raw)
                elif isinstance(raw, dict):
                    elements.append(
                        UIElement(
                            element_id=raw["element_id"],
                            role=raw.get("role", "element"),
                            name=raw.get("name", ""),
                            text=raw.get("text", raw.get("name", "")),
                            bounds=tuple(raw.get("bounds", (0, 0, 10, 10))),
                            source=raw.get("source", "synthetic"),
                            confidence=float(raw.get("confidence", 0.95)),
                            enabled=bool(raw.get("enabled", True)),
                            visible=bool(raw.get("visible", True)),
                            focused=bool(raw.get("focused", False)),
                        )
                    )
            sources.append("synthetic")

        app = _infer_application(window_title)
        screen_state = "browser_page" if url or "chrome" in app.lower() or "edge" in app.lower() else "desktop_window"
        return PerceptionResult(
            timestamp=frame.timestamp if frame else time.perf_counter(),
            active_window=window_title,
            application=app,
            screen_state=screen_state,
            elements=elements,
            url=url,
            state_version=state_version,
            raw_sources=sources,
        )
