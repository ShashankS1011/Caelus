"""Offline unit tests for expanded instant desktop command grammar and repeat/delta state."""

from __future__ import annotations

import time

from caelus.agent.instant_commands import (
    CONTINUE_SCROLL_CLICKS,
    DEFAULT_SCROLL_CLICKS,
    INSTANT_HOTKEY_COMMANDS,
    LARGE_SCROLL_CLICKS,
    SMALL_SCROLL_CLICKS,
    InstantCommandMatcher,
)
from caelus.core.service import _match_instant_desktop_command

FIXED_CURSOR = lambda: (500, 300)


def test_window_management_commands() -> None:
    m = InstantCommandMatcher()
    expected = {
        "snap left": ["win", "left"],
        "snap right": ["win", "right"],
        "maximize": ["win", "up"],
        "maximize window": ["win", "up"],
        "minimize": ["win", "down"],
        "minimize window": ["win", "down"],
        "show desktop": ["win", "d"],
        "switch window": ["alt", "tab"],
        "next window": ["alt", "tab"],
        "task view": ["win", "tab"],
    }
    for phrase, keys in expected.items():
        res = m.match(phrase)
        assert res is not None, phrase
        assert res[0] == "uia_hotkey"
        assert res[1]["keys"] == keys


def test_browser_editor_and_editing_commands() -> None:
    m = InstantCommandMatcher()
    expected = {
        "next tab": ["ctrl", "tab"],
        "previous tab": ["ctrl", "shift", "tab"],
        "prev tab": ["ctrl", "shift", "tab"],
        "new tab": ["ctrl", "t"],
        "reopen tab": ["ctrl", "shift", "t"],
        "reopen closed tab": ["ctrl", "shift", "t"],
        "close tab": ["ctrl", "w"],
        "go back": ["alt", "left"],
        "go forward": ["alt", "right"],
        "refresh": ["ctrl", "r"],
        "reload": ["ctrl", "r"],
        "refresh page": ["f5"],
        "reload page": ["f5"],
        "zoom in": ["ctrl", "="],
        "zoom out": ["ctrl", "-"],
        "reset zoom": ["ctrl", "0"],
        "find": ["ctrl", "f"],
        "find on page": ["ctrl", "f"],
        "search page": ["ctrl", "f"],
        "undo": ["ctrl", "z"],
        "undo that": ["ctrl", "z"],
        "redo": ["ctrl", "y"],
        "copy": ["ctrl", "c"],
        "copy that": ["ctrl", "c"],
        "paste": ["ctrl", "v"],
        "paste that": ["ctrl", "v"],
        "select all": ["ctrl", "a"],
        "save": ["ctrl", "s"],
        "save file": ["ctrl", "s"],
        "page down": ["pagedown"],
        "page up": ["pageup"],
        "scroll to top": ["ctrl", "home"],
        "scroll to bottom": ["ctrl", "end"],
    }
    for phrase, keys in expected.items():
        res = m.match(f"  Please   {phrase.upper()}!  ")
        assert res is not None, phrase
        assert res[0] == "uia_hotkey"
        assert res[1]["keys"] == keys


def test_stepped_and_directional_scroll() -> None:
    m = InstantCommandMatcher()

    down = m.match("scroll down", cursor_fn=FIXED_CURSOR)
    assert down == ("uia_scroll", {"x": 500, "y": 300, "direction": "down", "clicks": DEFAULT_SCROLL_CLICKS}, "Scrolled down")

    up_lot = m.match("scroll up a lot", cursor_fn=FIXED_CURSOR)
    assert up_lot is not None and up_lot[1]["direction"] == "up" and up_lot[1]["clicks"] == LARGE_SCROLL_CLICKS

    down_little = m.match("scroll down a little", cursor_fn=FIXED_CURSOR)
    assert down_little is not None and down_little[1]["clicks"] == SMALL_SCROLL_CLICKS

    explicit = m.match("scroll the page right 6", cursor_fn=FIXED_CURSOR)
    assert explicit is not None and explicit[1]["direction"] == "right" and explicit[1]["clicks"] == 6

    clamped = m.match("scroll down 99", cursor_fn=FIXED_CURSOR)
    assert clamped is not None and clamped[1]["clicks"] == 10


def test_false_positive_and_safety_guards() -> None:
    m = InstantCommandMatcher()
    reject = [
        "",
        "   ",
        "can you scroll down?",
        "next tab?",
        "please explain how to undo that, then redo it",
        "scroll down because I want to read the rest of this very long paragraph now",
        "close window",
        "alt+f4",
        "delete file",
        "permanently delete everything",
        "zoom in; then refresh",
    ]
    for phrase in reject:
        assert m.match(phrase, cursor_fn=FIXED_CURSOR) is None, f"Should reject: {phrase!r}"

    for keys, _ in INSTANT_HOTKEY_COMMANDS.values():
        assert ["alt", "f4"] != [k.lower() for k in keys]


def test_stateful_repeat_and_delta_memory() -> None:
    m = InstantCommandMatcher()
    # No prior command -> None
    assert m.match("again", cursor_fn=FIXED_CURSOR) is None
    assert m.match("repeat", cursor_fn=FIXED_CURSOR) is None
    assert m.match("a little more", cursor_fn=FIXED_CURSOR) is None
    assert m.match("keep scrolling", cursor_fn=FIXED_CURSOR) is None

    # Repeat returns a fresh copy
    first = m.match("new tab", cursor_fn=FIXED_CURSOR)
    assert first is not None
    m.record_last(first)
    again = m.match("do that again", cursor_fn=FIXED_CURSOR)
    assert again == first
    assert again is not first and again[1]["keys"] is not first[1]["keys"]
    # Incompatible prior command for "more" -> None
    assert m.match("a little more", cursor_fn=FIXED_CURSOR) is None
    assert m.match("keep going", cursor_fn=FIXED_CURSOR) is None

    # Scroll follow-up uses same direction and gentler step
    scrolled = m.match("scroll down a lot", cursor_fn=FIXED_CURSOR)
    assert scrolled is not None
    m.record_last(scrolled)
    more = m.match("a little more", cursor_fn=lambda: (640, 480))
    assert more == (
        "uia_scroll",
        {"x": 640, "y": 480, "direction": "down", "clicks": CONTINUE_SCROLL_CLICKS},
        "Scrolled down more",
    )
    keep = m.match("keep scrolling", cursor_fn=FIXED_CURSOR)
    assert keep is not None and keep[1]["direction"] == "down" and keep[1]["clicks"] == CONTINUE_SCROLL_CLICKS

    # Zoom follow-up repeats zoom
    zoom = m.match("zoom in", cursor_fn=FIXED_CURSOR)
    assert zoom is not None
    m.record_last(zoom)
    assert m.match("more", cursor_fn=FIXED_CURSOR) == zoom

    zoom_out = m.match("zoom out", cursor_fn=FIXED_CURSOR)
    assert zoom_out is not None
    m.record_last(zoom_out)
    assert m.match("a little more", cursor_fn=FIXED_CURSOR) == zoom_out


def test_latency_under_50ms_for_100_matches() -> None:
    m = InstantCommandMatcher()
    samples = ["snap left", "next tab", "scroll down a little", "save file", "how are you today?"]
    t0 = time.perf_counter()
    for i in range(100):
        m.match(samples[i % len(samples)], cursor_fn=FIXED_CURSOR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"100 matches took {elapsed_ms:.2f} ms"


def test_service_legacy_helper_compat() -> None:
    res = _match_instant_desktop_command("next tab")
    assert res == ("uia_hotkey", {"keys": ["ctrl", "tab"]}, "Switched to next tab")
    assert _match_instant_desktop_command("snap right") == (
        "uia_hotkey",
        {"keys": ["win", "right"]},
        "Snapped window right",
    )
    assert _match_instant_desktop_command("what is the weather?") is None


def test_all_instant_hotkeys_resolve_in_uia_vk_map() -> None:
    from caelus.tools.uia import _resolve_vk

    for phrase, (keys, _label) in INSTANT_HOTKEY_COMMANDS.items():
        for token in keys:
            vk = _resolve_vk(token)
            assert isinstance(vk, int) and vk > 0, f"{phrase!r} key {token!r} did not resolve"
