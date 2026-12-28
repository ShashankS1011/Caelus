"""Offline regression tests for Pass L1: hardlink pre-verification truncation and dangling symlink/junction bypass."""

import ctypes
import msvcrt
import os
import subprocess
from pathlib import Path

import pytest

from caelus.security import path_guard as pg_module
from caelus.security.path_guard import (
    BY_HANDLE_FILE_INFORMATION,
    FILE_ATTRIBUTE_REPARSE_POINT,
    PathSecurityViolationError,
    WindowsPathGuard,
)


def _make_junction(link_path: Path, target_path: Path) -> None:
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
        check=True,
        capture_output=True,
        text=True,
    )


def _write_handle_bytes(handle: int, data: bytes, append: bool = False) -> None:
    flags = os.O_WRONLY | (os.O_APPEND if append else 0)
    fd = msvcrt.open_osfhandle(handle, flags)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _read_handle_bytes(handle: int) -> bytes:
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY)
    try:
        return os.read(fd, 4096)
    finally:
        os.close(fd)


def test_hardlink_to_outside_victim_not_truncated_on_write(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    victim = outside / "victim.txt"
    payload = "IMPORTANT_DATA_MUST_SURVIVE"
    victim.write_text(payload, encoding="utf-8")

    link = ws / "innocent.txt"
    os.link(victim, link)

    for mode in ("w", "wb", "w+", "a", "ab", "r+"):
        with pytest.raises(PathSecurityViolationError, match="hardlinked"):
            guard.create_sandboxed_file_handle("innocent.txt", mode)
        assert victim.read_text(encoding="utf-8") == payload
        assert os.path.lexists(link)


def test_hardlink_to_workspace_env_not_truncated_on_write(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    env_file = ws / ".env"
    secret = "SECRET=123"
    env_file.write_text(secret, encoding="utf-8")

    link = ws / "innocent_env.txt"
    os.link(env_file, link)

    with pytest.raises(PathSecurityViolationError, match="hardlinked"):
        guard.create_sandboxed_file_handle("innocent_env.txt", "w")
    assert env_file.read_text(encoding="utf-8") == secret
    assert os.path.lexists(link)


def test_dangling_directory_junction_outside_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    target_sub = outside / "target_sub"
    target_sub.mkdir()
    junc = ws / "junc_escape"
    _make_junction(junc, target_sub)
    try:
        target_sub.rmdir()
        assert os.path.lexists(junc)
        assert not os.path.exists(junc)

        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.canonicalize("junc_escape/out.txt")

        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.authorize_path("junc_escape/out.txt", mode="write")

        with pytest.raises(PathSecurityViolationError):
            guard.create_sandboxed_file_handle("junc_escape/out.txt", "w")

        assert list(outside.iterdir()) == []
    finally:
        if os.path.lexists(junc):
            os.rmdir(junc)


def test_dangling_directory_junction_in_workspace_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    local_target = ws / "deleted_sub"
    local_target.mkdir()
    junc = ws / "junc_local"
    _make_junction(junc, local_target)
    try:
        local_target.rmdir()

        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.canonicalize("junc_local/out.txt")

        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.authorize_path("junc_local/out.txt", mode="write")

        with pytest.raises(PathSecurityViolationError, match="reparse point"):
            guard.create_sandboxed_file_handle("junc_local/out.txt", "w")
    finally:
        if os.path.lexists(junc):
            os.rmdir(junc)


def test_dangling_file_symlink_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    dangling = ws / "dangling.bat"
    evil_target = outside / "evil.bat"

    real_symlink_created = False
    try:
        os.symlink(str(evil_target), str(dangling))
        real_symlink_created = True
    except OSError:
        # Unprivileged Windows environment (WinError 1314): deterministically exercise
        # the exact lexists/islink/reparse rejection codepath without silently skipping.
        dangling_norm = os.path.normcase(os.path.normpath(str(dangling)))
        real_lexists = os.path.lexists
        real_islink = os.path.islink
        real_exists = os.path.exists

        def fake_lexists(p: os.PathLike[str] | str) -> bool:
            if os.path.normcase(os.path.normpath(str(p))) == dangling_norm:
                return True
            return real_lexists(p)

        def fake_islink(p: os.PathLike[str] | str) -> bool:
            if os.path.normcase(os.path.normpath(str(p))) == dangling_norm:
                return True
            return real_islink(p)

        def fake_exists(p: os.PathLike[str] | str) -> bool:
            if os.path.normcase(os.path.normpath(str(p))) == dangling_norm:
                return False
            return real_exists(p)

        monkeypatch.setattr(os.path, "lexists", fake_lexists)
        monkeypatch.setattr(os.path, "islink", fake_islink)
        monkeypatch.setattr(os.path, "exists", fake_exists)

    try:
        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.canonicalize("dangling.bat")

        with pytest.raises(PathSecurityViolationError, match="dangling symlink|broken reparse point"):
            guard.authorize_path("dangling.bat", mode="write")

        with pytest.raises(PathSecurityViolationError, match="symlink|reparse point"):
            guard.create_sandboxed_file_handle("dangling.bat", "w")

        assert not evil_target.exists()
    finally:
        if real_symlink_created and os.path.lexists(dangling):
            os.unlink(dangling)


def test_post_open_reparse_point_rejected_without_truncation_or_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    target = ws / "swapped.txt"
    original = "DO_NOT_WIPE_OR_DELETE"
    target.write_text(original, encoding="utf-8")

    real_get_info = pg_module.kernel32.GetFileInformationByHandle

    def fake_get_info(handle: int, info_ptr: object) -> int:
        res = real_get_info(handle, info_ptr)
        if res:
            info = ctypes.cast(info_ptr, ctypes.POINTER(BY_HANDLE_FILE_INFORMATION)).contents
            info.dwFileAttributes |= FILE_ATTRIBUTE_REPARSE_POINT
        return res

    monkeypatch.setattr(pg_module.kernel32, "GetFileInformationByHandle", fake_get_info)

    with pytest.raises(PathSecurityViolationError, match="reparse point"):
        guard.create_sandboxed_file_handle("swapped.txt", "w")

    assert target.exists()
    assert target.read_text(encoding="utf-8") == original


def test_legitimate_write_truncate_append_and_read(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = WindowsPathGuard(workspace_root=ws)

    # 1. Create new file via "w"
    target = ws / "note.txt"
    h = guard.create_sandboxed_file_handle("note.txt", "w")
    _write_handle_bytes(h, b"A" * 200)
    assert len(target.read_bytes()) == 200

    # 2. Overwrite 200-byte file with 5-byte payload via "w" (verifies post-verify SetEndOfFile)
    h = guard.create_sandboxed_file_handle("note.txt", "w")
    _write_handle_bytes(h, b"hello")
    assert target.read_bytes() == b"hello"

    # 3. Overwrite via "wb" and "w+"
    h = guard.create_sandboxed_file_handle("note.txt", "wb")
    _write_handle_bytes(h, b"bin")
    assert target.read_bytes() == b"bin"

    h = guard.create_sandboxed_file_handle("note.txt", "w+")
    _write_handle_bytes(h, b"wp")
    assert target.read_bytes() == b"wp"

    # 4. Append via "a" (pre-existing handle flags include GENERIC_WRITE, so caller opens fd with O_APPEND)
    h = guard.create_sandboxed_file_handle("note.txt", "a")
    _write_handle_bytes(h, b"!", append=True)
    assert target.read_bytes() == b"wp!"

    # 5. Read via "r"
    h = guard.create_sandboxed_file_handle("note.txt", "r")
    assert _read_handle_bytes(h) == b"wp!"
