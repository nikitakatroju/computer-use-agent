"""Event priority, action risk, and safety policy definitions."""

from __future__ import annotations

from enum import Enum, IntEnum


class EventPriority(IntEnum):
    """Configurable priority tiers for detected UI/system events."""

    VERY_LOW = 10   # Cursor movement, tiny visual noise
    LOW = 25        # Minor text change
    MEDIUM = 50     # Scroll / layout update / element state change
    HIGH = 75       # Active window change, navigation, important button appears
    CRITICAL = 100  # Error dialog, confirmation dialog, unexpected blocker


class EventType(str, Enum):
    """Canonical event types produced by the perception layer."""

    ERROR_DIALOG = "error_dialog"
    CONFIRMATION_DIALOG = "confirmation_dialog"
    POPUP_APPEARED = "popup_appeared"
    POPUP_DISAPPEARED = "popup_disappeared"
    ACTIVE_WINDOW_CHANGED = "active_window_changed"
    PAGE_NAVIGATION = "page_navigation"
    ELEMENT_APPEARED = "element_appeared"
    ELEMENT_DISAPPEARED = "element_disappeared"
    MAJOR_VISUAL_CHANGE = "major_visual_change"
    MINOR_TEXT_CHANGE = "minor_text_change"
    LAYOUT_CHANGE = "layout_change"
    PERIODIC_REFRESH = "periodic_refresh"
    CURSOR_MOVEMENT = "cursor_movement"


DEFAULT_EVENT_PRIORITIES: dict[EventType, EventPriority] = {
    EventType.ERROR_DIALOG: EventPriority.CRITICAL,
    EventType.CONFIRMATION_DIALOG: EventPriority.CRITICAL,
    EventType.POPUP_APPEARED: EventPriority.HIGH,
    EventType.POPUP_DISAPPEARED: EventPriority.MEDIUM,
    EventType.ACTIVE_WINDOW_CHANGED: EventPriority.HIGH,
    EventType.PAGE_NAVIGATION: EventPriority.HIGH,
    EventType.ELEMENT_APPEARED: EventPriority.HIGH,
    EventType.ELEMENT_DISAPPEARED: EventPriority.MEDIUM,
    EventType.MAJOR_VISUAL_CHANGE: EventPriority.HIGH,
    EventType.LAYOUT_CHANGE: EventPriority.MEDIUM,
    EventType.MINOR_TEXT_CHANGE: EventPriority.LOW,
    EventType.PERIODIC_REFRESH: EventPriority.LOW,
    EventType.CURSOR_MOVEMENT: EventPriority.VERY_LOW,
}

# Events that may be coalesced when occurring rapidly within a short window
COALESCEABLE_EVENTS: frozenset[EventType] = frozenset(
    {
        EventType.LAYOUT_CHANGE,
        EventType.MINOR_TEXT_CHANGE,
        EventType.CURSOR_MOVEMENT,
        EventType.MAJOR_VISUAL_CHANGE,
        EventType.PERIODIC_REFRESH,
    }
)


class RiskLevel(str, Enum):
    """Action risk classifications governing safety gate checks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Actions strictly allowed by the single executor (no arbitrary shell/Python).
ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "type_text",
        "press_key",
        "hotkey",
        "scroll",
        "move_mouse",
        "open_app",
        "focus_window",
        "navigate_url",
        "wait",
        "go_back",
        "new_tab",
        "close_tab",
        "create_folder",
        "move_file",
        "delete_file",
        "send_email",
        "install_software",
        "submit_sensitive",
    }
)

# Actions that always require explicit user confirmation regardless of model output.
CONFIRMATION_REQUIRED_ACTIONS: frozenset[str] = frozenset(
    {
        "delete_file",
        "send_email",
        "install_software",
        "submit_sensitive",
    }
)

# Actions that produce irreversible external side effects (must never blindly retry).
SIDE_EFFECT_ACTIONS: frozenset[str] = frozenset(
    {
        "delete_file",
        "send_email",
        "install_software",
        "submit_sensitive",
        "move_file",
    }
)

DEFAULT_ACTION_RISK: dict[str, RiskLevel] = {
    "scroll": RiskLevel.LOW,
    "move_mouse": RiskLevel.LOW,
    "wait": RiskLevel.LOW,
    "go_back": RiskLevel.LOW,
    "new_tab": RiskLevel.LOW,
    "focus_window": RiskLevel.LOW,
    "open_app": RiskLevel.LOW,
    "navigate_url": RiskLevel.LOW,
    "click": RiskLevel.LOW,
    "double_click": RiskLevel.MEDIUM,
    "right_click": RiskLevel.LOW,
    "type_text": RiskLevel.LOW,
    "press_key": RiskLevel.LOW,
    "hotkey": RiskLevel.MEDIUM,
    "close_tab": RiskLevel.MEDIUM,
    "create_folder": RiskLevel.MEDIUM,
    "move_file": RiskLevel.HIGH,
    "delete_file": RiskLevel.CRITICAL,
    "send_email": RiskLevel.CRITICAL,
    "install_software": RiskLevel.CRITICAL,
    "submit_sensitive": RiskLevel.CRITICAL,
}
