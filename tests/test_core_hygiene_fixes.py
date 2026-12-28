"""Offline regression tests for automation packaging, CLI help/dispatch, and telemetry turn IDs."""

from __future__ import annotations

import sys
import typing
from typing import List

import pytest

import caelus.automation as automation
from caelus import cli
from caelus.automation import event_triggers
from caelus.telemetry import LatencyTelemetry


def test_automation_is_proper_package_and_exports_public_api() -> None:
    assert automation.__file__ is not None
    assert automation.__file__.endswith("__init__.py")
    expected = (
        "EventTriggerEngine",
        "OSEvent",
        "TriggerRule",
        "TriggeredAction",
        "default_proactive_rules",
        "detect_clipboard_stack_trace",
        "scan_directory_drops",
    )
    for name in expected:
        assert hasattr(automation, name), f"Missing export: {name}"


def test_render_prompt_template_type_hints_resolve() -> None:
    hints = typing.get_type_hints(event_triggers._render_prompt_template)
    assert hints["fields"] == dict[str, str]


def test_cli_help_lists_all_v2_subcommands() -> None:
    help_text = cli.create_parser().format_help()
    for subcmd in (
        "daemon",
        "serve",
        "bench",
        "mcp",
        "voice",
        "proactive",
        "kg",
        "skills",
        "memory",
        "browser",
        "backup",
        "diagnostics",
    ):
        assert subcmd in help_text, f"Missing subcommand in help: {subcmd}"


def test_cli_main_dispatches_uppercase_daemon_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: List[List[str]] = []

    async def _fake_daemon(subargs: List[str]) -> int:
        captured.append(list(subargs))
        return 0

    monkeypatch.setattr(cli, "handle_daemon_command", _fake_daemon)
    monkeypatch.setattr(sys, "argv", ["caelus", "DAEMON", "--help"])
    cli.main()
    assert captured == [["--help"]]


def test_latency_telemetry_start_turn_avoids_same_millisecond_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("caelus.telemetry.time.time", lambda: 1700000000.123)
    tel = LatencyTelemetry()
    ids = [tel.start_turn().turn_id for _ in range(50)]
    assert len(set(ids)) == 50
    assert len(tel._active_turns) == 50
    assert all(tid.startswith("turn-1700000000123-") for tid in ids)
