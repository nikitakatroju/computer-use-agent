"""OCR fallback adapter (PaddleOCR when installed, safe empty fallback otherwise)."""

from __future__ import annotations

import time
from typing import Any

from perception.vision import UIElement


class OCRExtractor:
    """Fallback text-element extractor for UIs without accessibility or DOM APIs."""

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self._engine: Any = None
        self._available = False
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._engine = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
            self._available = True
        except Exception:
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def extract(self, image: Any, width: int = 0, height: int = 0) -> list[UIElement]:
        if not self._available or image is None:
            return []
        now = time.perf_counter()
        ocr_input = image
        if isinstance(image, (bytes, bytearray, memoryview)) and width > 0 and height > 0:
            try:
                import numpy as np  # type: ignore[import-not-found]

                bpp = len(image) // (width * height)
                if bpp >= 3:
                    arr = np.frombuffer(image, dtype=np.uint8, count=width * height * bpp).reshape(height, width, bpp)
                    ocr_input = arr[:, :, :3].copy()
            except Exception:
                return []
        try:
            results = self._engine.ocr(ocr_input, cls=True) or []
        except Exception:
            return []
        elements: list[UIElement] = []
        idx = 0
        for line in results:
            for item in line or []:
                box, (text, conf) = item
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                elements.append(
                    UIElement(
                        element_id=f"ocr_{idx:03d}",
                        role="text",
                        name=text,
                        text=text,
                        bounds=(min(xs), min(ys), max(xs), max(ys)),
                        source="ocr",
                        confidence=float(conf),
                        observed_at=now,
                    )
                )
                idx += 1
        return elements
