"""Offline unit tests for 1-click MCP presets and `caelus bench` latency summary CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from caelus.cli import handle_bench_command, handle_mcp_command, summarize_latency_jsonl
from caelus.tools.mcp_presets import (
    build_mcp_server_entry,
    get_mcp_preset,
    list_mcp_presets,
)


def test_mcp_presets_catalog_and_builders(tmp_path) -> None:
    assert list_mcp_presets() == []
    presets = list_mcp_presets(include_disabled=True)
    ids = [p.preset_id for p in presets]
    assert ids == ["playwright", "filesystem", "github"]
    assert all(p.enabled is False for p in presets)

    with pytest.raises(KeyError):
        get_mcp_preset("nonexistent")

    for pid in ids:
        with pytest.raises(ValueError, match="v2\\.0\\.0"):
            build_mcp_server_entry(pid, workspace_root=tmp_path)

    pw = build_mcp_server_entry("playwright", allow_disabled=True)
    assert pw["name"] == "playwright"
    assert pw["command"] == "npx"
    assert pw["args"] == ["-y", "@playwright/mcp@0.0.28"]
    assert pw["missing_env"] == []

    with pytest.raises(ValueError):
        build_mcp_server_entry("filesystem", allow_disabled=True)

    fs_entry = build_mcp_server_entry("filesystem", workspace_root=tmp_path, allow_disabled=True)
    assert fs_entry["args"] == ["-y", "@modelcontextprotocol/server-filesystem@2025.3.28", str(tmp_path.resolve())]
    assert fs_entry["missing_env"] == []

    gh_missing = build_mcp_server_entry("github", allow_disabled=True)
    assert gh_missing["missing_env"] == ["GITHUB_PERSONAL_ACCESS_TOKEN"]

    gh_token = "gh_demo_" + "tok_12345"
    gh_ready = build_mcp_server_entry(
        "github",
        env_overrides={"GITHUB_PERSONAL_ACCESS_TOKEN": gh_token},
        allow_disabled=True,
    )
    assert gh_ready["missing_env"] == []
    assert gh_ready["env"]["GITHUB_PERSONAL_ACCESS_TOKEN"] == gh_token


def test_cli_mcp_presets_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = handle_mcp_command(["presets", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == []


def test_bench_latency_summary_and_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    empty_res = summarize_latency_jsonl(missing)
    assert empty_res["records"] == 0
    assert empty_res["metrics"] == {}
    assert handle_bench_command(["--file", str(missing), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == 0

    trace = tmp_path / "turn_timeline.jsonl"
    rows = [
        {"ipc_ms": 10, "dispatch_ms": 20, "first_token_ms": 100, "total_ms": 500},
        {"ipc_ms": 20, "dispatch_ms": 40, "first_token_ms": 200, "total_ms": 700},
        {"ipc_ms": 30, "dispatch_ms": 60, "first_token_ms": 300, "total_ms": 900},
        {"ipc_ms": 40, "dispatch_ms": 80, "first_token_ms": 400, "total_ms": 1100},
    ]
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = summarize_latency_jsonl(trace)
    assert summary["records"] == 4
    assert summary["metrics"]["ipc_ms"] == {"count": 4, "p50": 20.0, "p95": 40.0, "avg": 25.0}
    assert summary["metrics"]["first_token_ms"] == {"count": 4, "p50": 200.0, "p95": 400.0, "avg": 250.0}
    assert summary["metrics"]["total_ms"] == {"count": 4, "p50": 700.0, "p95": 1100.0, "avg": 800.0}

    assert handle_bench_command(["--file", str(trace), "--json"]) == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json == summary
