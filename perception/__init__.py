"""Perception subsystem package."""

from perception.event_detector import DetectedEvent, EventDetector
from perception.frame_selector import FrameComparison, SmartFrameSelector
from perception.ui_detector import UnifiedUIDetector
from perception.vision import PerceptionResult, UIElement

__all__ = [
    "DetectedEvent",
    "EventDetector",
    "FrameComparison",
    "PerceptionResult",
    "SmartFrameSelector",
    "UIElement",
    "UnifiedUIDetector",
]
