"""Deterministic zero-LLM desktop command grammar with stateful repeat/delta memory."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

InstantAction = Tuple[str, Dict[str, Any], str]
CursorFn = Callable[[], Tuple[int, int]]

MAX_INSTANT_WORDS = 8
DEFAULT_SCROLL_CLICKS = 3
SMALL_SCROLL_CLICKS = 2
LARGE_SCROLL_CLICKS = 7
CONTINUE_SCROLL_CLICKS = 2
MIN_SCROLL_CLICKS = 1
MAX_SCROLL_CLICKS = 10

_DEFAULT_CURSOR: Tuple[int, int] = (960, 540)

INSTANT_HOTKEY_COMMANDS: Dict[str, Tuple[List[str], str]] = {
    # Window management (reversible only; never destructive close/alt+f4)
    "snap left": (["win", "left"], "Snapped window left"),
    "snap right": (["win", "right"], "Snapped window right"),
    "maximize": (["win", "up"], "Maximized window"),
    "maximize window": (["win", "up"], "Maximized window"),
    "minimize": (["win", "down"], "Minimized window"),
    "minimize window": (["win", "down"], "Minimized window"),
    "show desktop": (["win", "d"], "Toggled desktop view"),
    "switch window": (["alt", "tab"], "Switched window"),
    "next window": (["alt", "tab"], "Switched window"),
    "task view": (["win", "tab"], "Opened task view"),
    # Browser / editor navigation
    "next tab": (["ctrl", "tab"], "Switched to next tab"),
    "previous tab": (["ctrl", "shift", "tab"], "Switched to previous tab"),
    "prev tab": (["ctrl", "shift", "tab"], "Switched to previous tab"),
    "new tab": (["ctrl", "t"], "Opened a new tab"),
    "reopen tab": (["ctrl", "shift", "t"], "Reopened closed tab"),
    "reopen closed tab": (["ctrl", "shift", "t"], "Reopened closed tab"),
    "close tab": (["ctrl", "w"], "Closed active tab"),
    "go back": (["alt", "left"], "Navigated back"),
    "navigate back": (["alt", "left"], "Navigated back"),
    "go forward": (["alt", "right"], "Navigated forward"),
    "navigate forward": (["alt", "right"], "Navigated forward"),
    "refresh": (["ctrl", "r"], "Refreshed view"),
    "reload": (["ctrl", "r"], "Refreshed view"),
    "refresh page": (["f5"], "Refreshed page"),
    "reload page": (["f5"], "Refreshed page"),
    "zoom in": (["ctrl", "="], "Zoomed in"),
    "zoom out": (["ctrl", "-"], "Zoomed out"),
    "reset zoom": (["ctrl", "0"], "Reset zoom"),
    "find": (["ctrl", "f"], "Opened find bar"),
    "find on page": (["ctrl", "f"], "Opened find bar"),
    "search page": (["ctrl", "f"], "Opened find bar"),
    # Editing & clipboard
    "undo": (["ctrl", "z"], "Undid last action"),
    "undo that": (["ctrl", "z"], "Undid last action"),
    "redo": (["ctrl", "y"], "Redid last action"),
    "copy": (["ctrl", "c"], "Copied selection"),
    "copy that": (["ctrl", "c"], "Copied selection"),
    "paste": (["ctrl", "v"], "Pasted clipboard"),
    "paste that": (["ctrl", "v"], "Pasted clipboard"),
    "select all": (["ctrl", "a"], "Selected all"),
    "save": (["ctrl", "s"], "Saved active file"),
    "save file": (["ctrl", "s"], "Saved active file"),
    # Page & extreme scroll navigation
    "page down": (["pagedown"], "Scrolled down one page"),
    "page up": (["pageup"], "Scrolled up one page"),
    "scroll to top": (["ctrl", "home"], "Scrolled to top"),
    "scroll top": (["ctrl", "home"], "Scrolled to top"),
    "scroll to bottom": (["ctrl", "end"], "Scrolled to bottom"),
    "scroll bottom": (["ctrl", "end"], "Scrolled to bottom"),
}

_INSTANT_SCROLL_RE = re.compile(
    r"scroll\s+(?:the\s+page\s+)?(up|down|left|right)"
    r"(?:\s+(\d{1,2})|\s+(a\s+lot|much|a\s+bit|a\s+little|slightly|more))?"
)
_REPEAT_PHRASES = frozenset({"again", "do that again", "repeat"})
_MORE_PHRASES = frozenset({"a little more", "more", "keep scrolling", "keep going"})
_ZOOM_KEY_TUPLES = frozenset({("ctrl", "="), ("ctrl", "-")})


def _normalize_command_text(text: str) -> Optional[str]:
    raw = (text or "").strip()
    if not raw or raw.endswith("?"):
        return None
    if any(ch in raw for ch in (",", ";", ":", "?")):
        return None
    clean = re.sub(r"\s+", " ", raw.lower()).rstrip(".! ")
    if clean.startswith("please "):
        clean = clean[7:].strip()
    if not clean or len(clean.split(" ")) > MAX_INSTANT_WORDS:
        return None
    return clean


def _clone_action(action: InstantAction) -> InstantAction:
    tool_name, args, label = action
    copied: Dict[str, Any] = {
        k: (list(v) if isinstance(v, list) else v) for k, v in args.items()
    }
    return (tool_name, copied, label)


def _resolve_scroll_clicks(num_raw: Optional[str], qual_raw: Optional[str]) -> int:
    if num_raw is not None:
        return max(MIN_SCROLL_CLICKS, min(MAX_SCROLL_CLICKS, int(num_raw)))
    if qual_raw in ("a lot", "much"):
        return LARGE_SCROLL_CLICKS
    if qual_raw in ("a bit", "a little", "slightly"):
        return SMALL_SCROLL_CLICKS
    return DEFAULT_SCROLL_CLICKS


class InstantCommandMatcher:
    """Matches reversible desktop commands and tracks last action for repeat/delta follow-ups."""

    def __init__(self) -> None:
        self._last_action: Optional[InstantAction] = None

    def record_last(self, action: Optional[InstantAction]) -> None:
        self._last_action = _clone_action(action) if action is not None else None

    def clear_last(self) -> None:
        self._last_action = None

    def _match_followup(self, clean: str, cursor_fn: Optional[CursorFn]) -> Optional[InstantAction]:
        if self._last_action is None:
            return None
        if clean in _REPEAT_PHRASES:
            return _clone_action(self._last_action)
        if clean not in _MORE_PHRASES:
            return None

        last_tool, last_args, _ = self._last_action
        if last_tool == "uia_scroll":
            direction = str(last_args.get("direction") or "down")
            cx, cy = cursor_fn() if cursor_fn is not None else (
                int(last_args.get("x", _DEFAULT_CURSOR[0])),
                int(last_args.get("y", _DEFAULT_CURSOR[1])),
            )
            return (
                "uia_scroll",
                {"x": cx, "y": cy, "direction": direction, "clicks": CONTINUE_SCROLL_CLICKS},
                f"Scrolled {direction} more",
            )
        if last_tool == "uia_hotkey" and tuple(last_args.get("keys") or ()) in _ZOOM_KEY_TUPLES:
            return _clone_action(self._last_action)
        return None

    def match(self, text: str, cursor_fn: Optional[CursorFn] = None) -> Optional[InstantAction]:
        clean = _normalize_command_text(text)
        if clean is None:
            return None
        followup = self._match_followup(clean, cursor_fn)
        if followup is not None:
            return followup
        hk = INSTANT_HOTKEY_COMMANDS.get(clean)
        if hk is not None:
            keys, label = hk
            return ("uia_hotkey", {"keys": list(keys)}, label)
        m_scroll = _INSTANT_SCROLL_RE.fullmatch(clean)
        if m_scroll:
            direction = m_scroll.group(1)
            clicks = _resolve_scroll_clicks(m_scroll.group(2), m_scroll.group(3))
            cx, cy = cursor_fn() if cursor_fn is not None else _DEFAULT_CURSOR
            return (
                "uia_scroll",
                {"x": cx, "y": cy, "direction": direction, "clicks": clicks},
                f"Scrolled {direction}",
            )
        return None


def match_instant_desktop_command(
    text: str,
    cursor_fn: Optional[CursorFn] = None,
) -> Optional[InstantAction]:
    """Stateless matcher preserving the legacy `_match_instant_desktop_command` contract."""
    return InstantCommandMatcher().match(text, cursor_fn=cursor_fn)
