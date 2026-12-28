"""Offline regression tests for Pass D: clipboard_read gating & open_application lookup hardening."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from caelus.security.approval_manager import ApprovalManager, ApprovalResponse
from caelus.security.firewall import ExecutionFirewall, PermissionDeniedError
from caelus.security.path_guard import WindowsPathGuard
from caelus.types import PermissionTier


def _make_deny_fw(workspace_root: Path):
    am = ApprovalManager()
    prompts: list[str] = []

    def _deny_handler(req):
        prompts.append(req.tool_name)
        return ApprovalResponse(request_id=req.request_id, approved=False, reason="denied")

    am.register_handler(_deny_handler)
    fw = ExecutionFirewall(workspace_root=workspace_root, approval_manager=am)
    return fw, prompts


def _close_fw_quietly(fw: ExecutionFirewall) -> None:
    try:
        fw.audit_ledger.close()
    except Exception:
        pass
    try:
        cp = getattr(fw, "checkpoint_manager", None)
        if cp is not None and hasattr(cp, "close"):
            cp.close()
    except Exception:
        pass


@pytest.mark.parametrize(
    "prompt",
    [
        "don't read my clipboard",
        "toothpaste",
        "I copied this yesterday",
        "read my clipboard",
    ],
)
def test_clipboard_read_stays_tier2_for_keyword_prompts(tmp_path: Path, prompt: str) -> None:
    fw, prompts = _make_deny_fw(tmp_path)
    try:
        cap = fw.registry.get("clipboard_read")
        assert cap is not None
        assert cap.tier == PermissionTier.TIER_2_MUTATION

        fw.set_turn_user_message("sess-d", prompt)
        with patch("caelus.tools.uia.clipboard_read", return_value="secret-clip") as clip_mock:
            with pytest.raises(PermissionDeniedError):
                asyncio.run(fw.execute_tool("clipboard_read", {}, session_id="sess-d", role_id="architect"))

        clip_mock.assert_not_called()
        assert prompts == ["clipboard_read"]
    finally:
        _close_fw_quietly(fw)


def test_notepad_shadowing_in_workspace_cwd_and_path_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake_notepad = workspace / "notepad.exe"
    fake_notepad.write_bytes(b"MZ" + b"\x00" * 256)

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("PATH", str(workspace) + os.pathsep + os.environ.get("PATH", ""))

    found = ExecutionFirewall._find_installed_exe("notepad.exe", workspace_root=workspace)
    found_no_ws = ExecutionFirewall._find_installed_exe("notepad.exe")
    resolved, _, is_allowlisted = ExecutionFirewall._resolve_application_executable("notepad", workspace)

    assert is_allowlisted is True
    for candidate in (found, found_no_ws, resolved):
        assert candidate is not None
        assert os.path.normcase(str(candidate.resolve())) != os.path.normcase(str(fake_notepad.resolve()))
        assert candidate.name.lower() == "notepad.exe"
        assert "system32" in str(candidate).lower() or "windows" in str(candidate).lower()


def test_temp_and_workspace_only_binary_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ws_shadow = workspace / "shadowapp.exe"
    ws_shadow.write_bytes(b"MZ" + b"\x00" * 256)

    temp_root = Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=temp_root) as td:
        temp_shadow = Path(td) / "shadowapp.exe"
        temp_shadow.write_bytes(b"MZ" + b"\x00" * 256)

        monkeypatch.chdir(workspace)
        monkeypatch.setenv("PATH", f"{workspace}{os.pathsep}{td}{os.pathsep}{os.environ.get('PATH', '')}")

        assert ExecutionFirewall._find_installed_exe("shadowapp.exe", workspace_root=workspace) is None
        with pytest.raises(ValueError, match="could not be found"):
            ExecutionFirewall._resolve_application_executable("shadowapp", workspace)

        # Even if added to _APP_ALLOWLIST, temp/workspace shadowing must fail cleanly
        with patch.dict(ExecutionFirewall._APP_ALLOWLIST, {"shadowapp": ("shadowapp.exe", ("shadow",))}):
            with pytest.raises(ValueError, match="could not be found"):
                ExecutionFirewall._resolve_application_executable("shadowapp", workspace)


def test_app_paths_and_start_menu_reject_workspace_allowed_root_and_temp(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    extra_root = tmp_path / "extra_allowed"
    workspace.mkdir()
    extra_root.mkdir()
    pg = WindowsPathGuard(workspace_root=workspace, allowed_roots=[workspace, extra_root])

    ws_exe = workspace / "evil_ws.exe"
    extra_exe = extra_root / "evil_extra.exe"
    ws_exe.write_bytes(b"MZ" + b"\x00" * 256)
    extra_exe.write_bytes(b"MZ" + b"\x00" * 256)

    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as td:
        temp_exe = Path(td) / "evil_temp.exe"
        temp_exe.write_bytes(b"MZ" + b"\x00" * 256)

        for target in (ws_exe, extra_exe, temp_exe):
            with patch.object(ExecutionFirewall, "_resolve_from_app_paths", return_value=target), \
                 patch.object(ExecutionFirewall, "_resolve_from_start_menu", return_value=None):
                with pytest.raises(PermissionDeniedError, match="excluded directory"):
                    ExecutionFirewall._resolve_application_executable("CustomEvilApp", workspace, path_guard=pg)

            with patch.object(ExecutionFirewall, "_resolve_from_app_paths", return_value=None), \
                 patch.object(ExecutionFirewall, "_resolve_from_start_menu", return_value=target):
                with pytest.raises(PermissionDeniedError, match="excluded directory"):
                    ExecutionFirewall._resolve_application_executable("CustomEvilApp", workspace, path_guard=pg)


def test_trusted_system_binary_resolves_cleanly(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    real_notepad = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "notepad.exe"
    if not real_notepad.is_file():
        pytest.skip("System32\\notepad.exe not present on this host")

    found = ExecutionFirewall._find_installed_exe("notepad.exe", workspace_root=workspace)
    resolved, title_hints, is_allowlisted = ExecutionFirewall._resolve_application_executable("notepad", workspace)

    assert is_allowlisted is True
    assert "notepad" in title_hints
    assert found is not None and os.path.normcase(str(found.resolve())) == os.path.normcase(str(real_notepad.resolve()))
    assert os.path.normcase(str(resolved.resolve())) == os.path.normcase(str(real_notepad.resolve()))
