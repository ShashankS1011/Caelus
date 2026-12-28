"""Offline unit tests for privacy-gated OS-event proactive triggers engine."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from caelus.automation.event_triggers import (
    EventTriggerEngine,
    OSEvent,
    TriggerRule,
    TriggeredAction,
    detect_clipboard_stack_trace,
    scan_directory_drops,
)
from caelus.memory.ambient_timeline import AmbientPrivacyFilter


def test_detect_clipboard_stack_trace_languages_privacy_and_redaction() -> None:
    secret_val = "tok" + "9988776655443322"
    bearer = "Bea" + "rer " + secret_val

    py_trace = f"Traceback (most recent call last):\n  File 'a.py', line 1\nValueError: {bearer}"
    ev_py = detect_clipboard_stack_trace(py_trace, source_app="WindowsTerminal.exe", window_title="pytest")
    assert ev_py is not None
    assert ev_py.kind == "clipboard_error"
    assert ev_py.payload["language"] == "python"
    assert secret_val not in ev_py.summary
    assert "[REDACTED]" in ev_py.summary

    rust_trace = "thread 'main' panicked at 'boom', src/main.rs:12:5"
    ev_rs = detect_clipboard_stack_trace(rust_trace)
    assert ev_rs is not None
    assert ev_rs.payload["language"] == "rust"

    rust_err = "error[E0382]: borrow of moved value: `x`"
    assert detect_clipboard_stack_trace(rust_err) is not None

    js_trace = "TypeError: Cannot read properties of undefined\n    at render (app.tsx:10:4)"
    ev_js = detect_clipboard_stack_trace(js_trace)
    assert ev_js is not None
    assert ev_js.payload["language"] == "javascript"

    # Plain prose ignored
    assert detect_clipboard_stack_trace("Just copying a normal paragraph.") is None

    # Sensitive app/window blocked
    pf = AmbientPrivacyFilter(excluded_apps=["VaultApp.exe"])
    assert detect_clipboard_stack_trace(py_trace, source_app="1password.exe", privacy_filter=pf) is None
    assert detect_clipboard_stack_trace(py_trace, source_app="chrome.exe", window_title="Incognito", privacy_filter=pf) is None
    assert detect_clipboard_stack_trace(py_trace, source_app="vaultapp", privacy_filter=pf) is None


def test_scan_directory_drops_filters_partials_extensions_and_dedupes(tmp_path: Path) -> None:
    known: set[str] = set()
    (tmp_path / "draft.crdownload").write_text("partial", encoding="utf-8")
    (tmp_path / "cache.tmp").write_text("tmp", encoding="utf-8")
    (tmp_path / "part.part").write_text("part", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored ext", encoding="utf-8")
    (tmp_path / "report.pdf").write_text("pdf", encoding="utf-8")

    events, known = scan_directory_drops(tmp_path, known, extensions=[".pdf", "csv"])
    assert len(events) == 1
    assert events[0].kind == "file_dropped"
    assert events[0].payload["filename"] == "report.pdf"

    # Second scan with updated known_files does not re-fire
    events_again, known = scan_directory_drops(tmp_path, known, extensions=[".pdf", "csv"])
    assert events_again == []

    # New matching file triggers once
    (tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    events_new, known = scan_directory_drops(tmp_path, known, extensions=[".pdf", "csv"])
    assert len(events_new) == 1
    assert events_new[0].payload["filename"] == "data.csv"


def test_event_trigger_engine_rules_privacy_redaction_and_cooldown() -> None:
    now = [100.0]
    fired: List[TriggeredAction] = []
    api_kv = "api" + "_key=" + "abc" + "1234567890def"

    rules = [
        TriggerRule(
            rule_id="build_fail",
            name="Build Fail",
            event_kind="build_failed",
            pattern="cargo|tsc",
            companion_id="orbita",
            role_id="architect",
            prompt_template="Fix: {summary}",
            cooldown_seconds=30.0,
            enabled=True,
        ),
        TriggerRule(
            rule_id="disabled_rule",
            name="Disabled",
            event_kind="build_failed",
            pattern="",
            enabled=False,
        ),
    ]
    engine = EventTriggerEngine(rules=rules, on_trigger=fired.append, clock=lambda: now[0])

    with pytest.raises(ValueError):
        engine.evaluate(OSEvent(kind="unknown_kind", source_app="app", window_title="", summary=""))

    # Blocked sensitive app produces no trigger
    blocked_ev = OSEvent(
        kind="build_failed",
        source_app="Bitwarden.exe",
        window_title="Vault",
        summary="cargo check failed",
    )
    assert engine.evaluate(blocked_ev) == []

    # Non-matching pattern produces no trigger
    other_ev = OSEvent(kind="build_failed", source_app="term", window_title="", summary="lint warning")
    assert engine.evaluate(other_ev) == []

    # Matching event fires and scrubs secrets
    ev = OSEvent(
        kind="build_failed",
        source_app="WindowsTerminal.exe",
        window_title="build",
        summary=f"cargo check failed ({api_kv})",
    )
    actions1 = engine.evaluate(ev)
    assert len(actions1) == 1
    assert actions1[0].rule_id == "build_fail"
    assert actions1[0].companion_id == "orbita"
    assert "abc1234567890def" not in actions1[0].prompt
    assert "[REDACTED]" in actions1[0].prompt

    # Within cooldown window -> suppressed
    now[0] = 120.0
    assert engine.evaluate(ev) == []

    # At cooldown boundary -> fires again
    now[0] = 130.0
    actions2 = engine.evaluate(ev)
    assert len(actions2) == 1
    assert len(fired) == 2
