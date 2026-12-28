"""Offline unit tests for AmbientPrivacyFilter, AmbientTimelineStore, and WorkflowMiner."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from caelus.memory.ambient_timeline import (
    AmbientEvent,
    AmbientPrivacyFilter,
    AmbientTimelineStore,
)
from caelus.memory.workflow_miner import WorkflowMiner


def _iso_offset(hours_delta: float = 0.0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(hours=hours_delta)
    return dt.isoformat().replace("+00:00", "Z")


def test_privacy_filter_blocks_sensitive_apps_and_windows() -> None:
    pf = AmbientPrivacyFilter(excluded_apps=["AcmeVault.exe"])

    assert pf.is_blocked("1Password.exe", "Personal Vault") is True
    assert pf.is_blocked("Bitwarden", "Unlock") is True
    assert pf.is_blocked("KeePassXC.exe", "db.kdbx") is True
    assert pf.is_blocked("msedge.exe", "Docs - InPrivate") is True
    assert pf.is_blocked("chrome.exe", "New Tab - Incognito") is True
    assert pf.is_blocked("firefox.exe", "Private Browsing") is True
    assert pf.is_blocked("chrome.exe", "Sign in to Workspace") is True
    assert pf.is_blocked("chrome.exe", "Log in - Portal") is True
    assert pf.is_blocked("chrome.exe", "Online Banking Summary") is True
    assert pf.is_blocked("acmevault", "Main") is True

    assert pf.is_blocked("code.exe", "ambient_timeline.py - CAELUS") is False
    assert pf.is_blocked("WindowsTerminal.exe", "pytest") is False


def test_privacy_filter_redacts_secrets_constructed_at_runtime() -> None:
    pf = AmbientPrivacyFilter()

    bearer_tok = "Bea" + "rer " + "tok" + "9f8e7d6c5b4a3210"
    api_kv = "api" + "_key=" + "val" + "9876543210abcdef"
    pw_kv = "pass" + "word=" + "hunter" + "2!xyz"
    jwt_tok = ".".join(["eyJ" + "a" * 16, "b" * 20, "c" * 16])
    hex_tok = "dead" + "beef" * 8
    b64_tok = "AbCd" * 10 + "=="
    sk_tok = "sk" + "-" + "x" * 24

    sample = " | ".join([bearer_tok, api_kv, pw_kv, jwt_tok, hex_tok, b64_tok, sk_tok])
    scrubbed = pf.redact(sample)

    assert "tok9f8e7d6c5b4a3210" not in scrubbed
    assert "val9876543210abcdef" not in scrubbed
    assert "hunter2!xyz" not in scrubbed
    assert jwt_tok not in scrubbed
    assert hex_tok not in scrubbed
    assert b64_tok not in scrubbed
    assert sk_tok not in scrubbed
    assert "[REDACTED]" in scrubbed

    meta = pf.scrub_metadata({"auth_header": bearer_tok, "file": "main.py", "note": api_kv})
    assert meta["auth_header"] == "[REDACTED]"
    assert meta["file"] == "main.py"
    assert "val9876543210abcdef" not in meta["note"]


def test_timeline_store_wal_dedupe_search_recent_and_prune(tmp_path) -> None:
    db_file = tmp_path / "ambient.db"
    secret_kv = "api" + "_key=" + "xyz" + "1234567890abcd"

    with AmbientTimelineStore(db_file, dedupe_seconds=10.0) as store:
        mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        with pytest.raises(ValueError):
            store.record_event("code.exe", "title", "invalid_kind")

        # Sensitive window is blocked
        assert store.record_event("1password.exe", "Vault", "window_focus", "secret") is None

        ts_old = _iso_offset(hours_delta=-24 * 20)
        ts_recent_1 = _iso_offset(hours_delta=-2.0)
        ts_recent_2 = _iso_offset(hours_delta=-0.5)
        ts_dup = (
            datetime.fromisoformat(ts_recent_2.replace("Z", "+00:00")) + timedelta(seconds=4)
        ).isoformat().replace("+00:00", "Z")

        id_old = store.record_event(
            "code.exe", "old.py", "file_activity", "legacy refactor", timestamp_utc=ts_old
        )
        id_1 = store.record_event(
            "WindowsTerminal.exe",
            "pytest",
            "terminal_error",
            f"AssertionError with {secret_kv}",
            timestamp_utc=ts_recent_1,
        )
        id_2 = store.record_event(
            "code.exe", "service.py", "window_focus", "fixing assertion", timestamp_utc=ts_recent_2
        )
        # Duplicate within dedupe_seconds is suppressed
        id_dup = store.record_event(
            "code.exe", "service.py", "window_focus", "fixing assertion", timestamp_utc=ts_dup
        )

        assert isinstance(id_old, int)
        assert isinstance(id_1, int)
        assert isinstance(id_2, int)
        assert id_dup is None

        # Search filters by token, app_filter, and since_hours; secrets scrubbed
        hits = store.search("assertion", limit=10, app_filter="terminal", since_hours=6.0)
        assert len(hits) == 1
        assert hits[0].id == id_1
        assert "xyz1234567890abcd" not in hits[0].summary_text
        assert "[REDACTED]" in hits[0].summary_text

        # Recent returns newest first
        rec = store.recent(limit=5, since_hours=24.0)
        assert [e.id for e in rec] == [id_2, id_1]

        # Prune removes the 20-day-old row
        deleted = store.prune_older_than(days=14)
        assert deleted == 1
        all_remaining = store.recent(limit=10)
        assert [e.id for e in all_remaining] == [id_2, id_1]


def _make_event(ts: datetime, app: str, kind: str, title: str = "") -> AmbientEvent:
    return AmbientEvent(
        id=None,
        timestamp_utc=ts.isoformat().replace("+00:00", "Z"),
        app_name=app,
        window_title=title or f"{app} window",
        event_kind=kind,
        summary_text="",
        metadata={},
    )


def test_workflow_miner_discovers_ranked_pruned_patterns() -> None:
    base = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
    events: list[AmbientEvent] = []

    # 3 sessions with recurring 3-step workflow (plus consecutive duplicate code focus)
    for sess_idx in range(3):
        t0 = base + timedelta(hours=sess_idx * 2)
        events.extend(
            [
                _make_event(t0, "code.exe", "window_focus"),
                _make_event(t0 + timedelta(minutes=1), "code.exe", "window_focus"),
                _make_event(t0 + timedelta(minutes=2), "terminal.exe", "terminal_error"),
                _make_event(t0 + timedelta(minutes=3), "browser.exe", "browser_tab"),
            ]
        )

    # 1 extra session with a shorter 2-step workflow (4th occurrence for code -> terminal)
    t_extra = base + timedelta(hours=8)
    events.extend(
        [
            _make_event(t_extra, "code.exe", "window_focus"),
            _make_event(t_extra + timedelta(minutes=1), "terminal.exe", "terminal_error"),
        ]
    )

    # 1 one-off noise session that should be ignored
    t_noise = base + timedelta(hours=12)
    events.extend(
        [
            _make_event(t_noise, "spotify.exe", "window_focus"),
            _make_event(t_noise + timedelta(minutes=1), "notepad.exe", "file_activity"),
        ]
    )

    # Shuffle order to verify chronological sorting
    reversed_events = list(reversed(events))
    suggestions = WorkflowMiner.discover(
        reversed_events,
        min_occurrences=3,
        min_steps=2,
        max_steps=4,
        session_gap_minutes=15.0,
    )

    assert len(suggestions) == 2
    by_steps = {tuple(s.steps): s for s in suggestions}

    two_step = ("code:window_focus", "terminal:terminal_error")
    three_step = ("code:window_focus", "terminal:terminal_error", "browser:browser_tab")
    # ("terminal:terminal_error", "browser:browser_tab") had count 3 == three_step count 3, so pruned!
    assert ("terminal:terminal_error", "browser:browser_tab") not in by_steps
    assert two_step in by_steps
    assert three_step in by_steps

    assert suggestions[0].steps == list(two_step)
    assert suggestions[0].occurrences == 4
    assert suggestions[1].steps == list(three_step)
    assert suggestions[1].occurrences == 3
    for s in suggestions:
        assert s.pattern_id.startswith("wf-")
        assert 0.0 < s.confidence <= 1.0
        assert s.suggested_trigger
        assert s.suggested_prompt
        assert len(s.sample_timestamps) == s.occurrences

    # Deterministic output on repeated runs
    assert WorkflowMiner().discover(events, min_occurrences=3) == suggestions
