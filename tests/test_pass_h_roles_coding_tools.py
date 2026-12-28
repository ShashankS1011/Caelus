"""Offline regression tests for Pass H: local role tool caps and write_file undo ordering."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pytest

from caelus.companions.roles import (
    LOCAL_MAX_TOOLS,
    SPECIALIST_ROLES,
    cap_tools_for_local_tier,
)
from caelus.core.service import _GENERAL_CHAT_EXCLUDED_TOOLS
from caelus.security.firewall import ExecutionFirewall
from caelus.security.path_guard import PathSecurityViolationError, WindowsPathGuard
from caelus.tools.coding_tools import HandleFirstCodingTools

_ALL_INTENTS = (
    "chat",
    "swarm",
    "coding",
    "desktop",
    "research",
    "research_files",
    "default",
    None,
)


def _names(items) -> List[str]:
    return [d.name for d in items]


def test_local_cap_keeps_request_tools_and_run_build_tests_for_all_roles(tmp_path: Path) -> None:
    fw = ExecutionFirewall(workspace_root=tmp_path)
    for role_id in SPECIALIST_ROLES:
        for intent in _ALL_INTENTS:
            defs = fw.get_tool_definitions(
                role_id=role_id,
                task_intent=intent,
                include_deferred=(intent is None),
            )
            if intent == "chat":
                defs = [d for d in defs if d.name not in _GENERAL_CHAT_EXCLUDED_TOOLS]
            full_names = _names(defs)

            cloud_out = _names(
                cap_tools_for_local_tier(defs, tier="cloud", max_tools=LOCAL_MAX_TOOLS, task_intent=intent)
            )
            assert cloud_out == full_names

            local_out = _names(
                cap_tools_for_local_tier(defs, tier="local", max_tools=LOCAL_MAX_TOOLS, task_intent=intent)
            )
            assert len(local_out) <= LOCAL_MAX_TOOLS
            assert len(local_out) == len(set(local_out)), f"duplicates for role={role_id} intent={intent}: {local_out}"

            if "request_tools" in full_names:
                assert "request_tools" in local_out, (
                    f"request_tools dropped for role={role_id} intent={intent}: {local_out}"
                )
            if "run_build_tests" in full_names:
                assert "run_build_tests" in local_out, (
                    f"run_build_tests dropped for role={role_id} intent={intent}: {local_out}"
                )
            if intent == "swarm" and "run_swarm" in full_names:
                assert local_out[0] == "run_swarm"


def test_cap_tools_for_local_tier_deduplicates_duplicate_names(tmp_path: Path) -> None:
    fw = ExecutionFirewall(workspace_root=tmp_path)
    defs = fw.get_tool_definitions(role_id="architect", task_intent="coding")
    duplicated = defs + defs[:4]
    capped = _names(
        cap_tools_for_local_tier(duplicated, tier="local", max_tools=LOCAL_MAX_TOOLS, task_intent="coding")
    )
    assert len(capped) <= LOCAL_MAX_TOOLS
    assert len(capped) == len(set(capped))
    assert "request_tools" in capped
    assert "run_build_tests" in capped


def test_write_file_rejects_outside_paths_without_calling_push_undo(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    tools = HandleFirstCodingTools(WindowsPathGuard(workspace_root=ws))
    calls: List[Tuple[str, bytes]] = []
    orig_push = tools._push_undo

    def _spy(target: Path, raw_bytes: bytes) -> None:
        calls.append((str(target), raw_bytes))
        orig_push(target, raw_bytes)

    tools._push_undo = _spy  # type: ignore[method-assign]

    for bad_target in (ws / ".." / "secret.txt", secret):
        with pytest.raises(PathSecurityViolationError):
            tools.write_file(bad_target, "overwritten")

    assert secret.read_text(encoding="utf-8") == "TOP_SECRET_OUTSIDE"
    assert calls == []
    assert dict(tools._undo_stack) == {}


def test_write_file_validates_write_mode_and_encoding_before_push_undo(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    app = ws / "app.py"
    app.write_text("orig = 1\n", encoding="utf-8")

    class _ReadOnlyGuard(WindowsPathGuard):
        def authorize_path(self, path_str: str, mode: str = "read") -> Path:
            resolved = super().authorize_path(path_str, mode=mode)
            if mode == "write":
                raise PathSecurityViolationError(f"write denied for {path_str}")
            return resolved

    ro_tools = HandleFirstCodingTools(_ReadOnlyGuard(workspace_root=ws))
    ro_calls: List[Tuple[str, bytes]] = []
    ro_tools._push_undo = lambda t, b: ro_calls.append((str(t), b))  # type: ignore[method-assign]
    with pytest.raises(PathSecurityViolationError, match="write denied"):
        ro_tools.write_file(app, "mutated = 2\n")
    assert app.read_text(encoding="utf-8") == "orig = 1\n"
    assert ro_calls == []
    assert dict(ro_tools._undo_stack) == {}

    rw_tools = HandleFirstCodingTools(WindowsPathGuard(workspace_root=ws))
    rw_calls: List[Tuple[str, bytes]] = []
    rw_tools._push_undo = lambda t, b: rw_calls.append((str(t), b))  # type: ignore[method-assign]
    with pytest.raises(UnicodeEncodeError):
        rw_tools.write_file(app, "caf\u00e9", encoding="ascii")
    assert app.read_text(encoding="utf-8") == "orig = 1\n"
    assert rw_calls == []
    assert dict(rw_tools._undo_stack) == {}


def test_write_file_in_workspace_pushes_canonical_undo_and_restores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    app = ws / "app.py"
    app.write_text("v1 = True\n", encoding="utf-8")
    tools = HandleFirstCodingTools(WindowsPathGuard(workspace_root=ws))

    tools.write_file(app, "v2 = True\n")
    assert app.read_text(encoding="utf-8") == "v2 = True\n"
    assert tools.undo_last_edit(app) is True
    assert app.read_text(encoding="utf-8") == "v1 = True\n"

    monkeypatch.chdir(ws)
    tools.write_file("app.py", "v3 = True\n")
    assert app.read_text(encoding="utf-8") == "v3 = True\n"
    assert tools.undo_last_edit("app.py") is True
    assert app.read_text(encoding="utf-8") == "v1 = True\n"
