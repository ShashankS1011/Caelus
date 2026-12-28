"""OS-event automation and proactive trigger primitives for CAELUS."""

from caelus.automation.event_triggers import (
    VALID_OS_EVENT_KINDS,
    EventTriggerEngine,
    OSEvent,
    TriggerRule,
    TriggeredAction,
    default_proactive_rules,
    detect_clipboard_stack_trace,
    scan_directory_drops,
)

__all__ = [
    "EventTriggerEngine",
    "OSEvent",
    "TriggerRule",
    "TriggeredAction",
    "VALID_OS_EVENT_KINDS",
    "default_proactive_rules",
    "detect_clipboard_stack_trace",
    "scan_directory_drops",
]
