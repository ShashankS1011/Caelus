"""Offline unit tests for Pass I: Named Pipe SDDL fail-closed, _sa lifecycle, and VoicePipeline task_done guard."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
from unittest.mock import MagicMock

import pytest

from caelus.ipc import server as ipc_server_mod
from caelus.ipc.server import NamedPipeServer
from caelus.speech.pipeline import VoicePipeline


def _make_stub_core(user_sid: str = "S-1-5-21-1000-2000-3000-1001") -> MagicMock:
    core = MagicMock()
    core.user_sid = user_sid
    core.firewall = None
    return core


def _make_voice_pipeline() -> VoicePipeline:
    return VoicePipeline(
        stt=MagicMock(),
        tts=MagicMock(),
        gateway=MagicMock(),
        capture=MagicMock(),
        vad=MagicMock(),
    )


def _mock_sddl_allocator(monkeypatch: pytest.MonkeyPatch, handles: list[int]) -> list[str]:
    seen_sddl: list[str] = []
    idx = {"n": 0}

    def fake_convert(sddl: str, rev: int, p_sd_out, p_size) -> int:
        assert rev == 1
        seen_sddl.append(sddl)
        handle = handles[idx["n"]]
        idx["n"] += 1
        ctypes.cast(p_sd_out, ctypes.POINTER(ctypes.c_void_p)).contents.value = handle
        return 1

    monkeypatch.setattr(
        ipc_server_mod.advapi32,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        fake_convert,
    )
    return seen_sddl


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SDDL API requires Windows")
def test_sddl_compile_failure_fails_closed_without_binding_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    create_spy = MagicMock()
    monkeypatch.setattr(ipc_server_mod.kernel32, "CreateNamedPipeW", create_spy)
    monkeypatch.setattr(
        ipc_server_mod.advapi32,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        lambda *args: 0,
    )

    srv = NamedPipeServer(core_service=_make_stub_core(), pipe_name=r"\\.\pipe\caelus-test-pass-i-fail")
    assert srv._sa is None
    assert srv._p_sd is None

    with pytest.raises(RuntimeError, match="security descriptor"):
        srv._init_security_descriptor()
    assert srv._sa is None
    assert srv._p_sd is None
    create_spy.assert_not_called()

    with pytest.raises(RuntimeError, match="security descriptor"):
        srv.start()
    assert srv._running is False
    assert srv._sa is None
    assert srv._p_sd is None
    create_spy.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SDDL API requires Windows")
def test_sddl_exception_null_pointer_and_missing_advapi32_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    create_spy = MagicMock()
    monkeypatch.setattr(ipc_server_mod.kernel32, "CreateNamedPipeW", create_spy)

    def boom(*args):
        raise OSError("SID lookup failure")

    srv = NamedPipeServer(core_service=_make_stub_core(), pipe_name=r"\\.\pipe\caelus-test-pass-i-exc")

    monkeypatch.setattr(ipc_server_mod.advapi32, "ConvertStringSecurityDescriptorToSecurityDescriptorW", boom)
    with pytest.raises(RuntimeError, match="SID lookup failure"):
        srv._init_security_descriptor()
    assert srv._sa is None
    assert srv._p_sd is None

    # Truthy return but null security descriptor pointer must still fail closed.
    monkeypatch.setattr(
        ipc_server_mod.advapi32,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        lambda *args: 1,
    )
    with pytest.raises(RuntimeError, match="security descriptor"):
        srv._init_security_descriptor()
    assert srv._sa is None
    assert srv._p_sd is None

    monkeypatch.setattr(ipc_server_mod, "advapi32", None)
    with pytest.raises(RuntimeError, match="advapi32"):
        srv._init_security_descriptor()
    assert srv._sa is None
    assert srv._p_sd is None

    create_spy.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 Named Pipe API requires Windows")
@pytest.mark.parametrize("running", [False, True])
def test_listener_loop_refuses_to_bind_when_sa_is_none(monkeypatch: pytest.MonkeyPatch, running: bool) -> None:
    create_spy = MagicMock()
    monkeypatch.setattr(ipc_server_mod.kernel32, "CreateNamedPipeW", create_spy)

    srv = NamedPipeServer(core_service=_make_stub_core(), pipe_name=r"\\.\pipe\caelus-test-pass-i-guard")
    srv._sa = None
    srv._running = running

    with pytest.raises(RuntimeError, match="Security descriptor"):
        srv._listener_loop()
    create_spy.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SDDL API requires Windows")
def test_stop_frees_descriptor_once_and_restart_rebuilds_fresh_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_sddl = _mock_sddl_allocator(monkeypatch, [0x1111, 0x2222])
    freed: list[int] = []

    def fake_local_free(ptr) -> int:
        freed.append(ptr.value if hasattr(ptr, "value") else ptr)
        return 0

    monkeypatch.setattr(ipc_server_mod.kernel32, "LocalFree", fake_local_free)

    srv = NamedPipeServer(core_service=_make_stub_core(), pipe_name=r"\\.\pipe\caelus-test-pass-i-restart")
    monkeypatch.setattr(srv, "_listener_loop", lambda: None)

    srv.start()
    assert srv._p_sd is not None and srv._p_sd.value == 0x1111
    assert srv._sa is not None and srv._sa.lpSecurityDescriptor == 0x1111

    srv.stop()
    assert freed == [0x1111]
    assert srv._p_sd is None
    assert srv._sa is None

    # Idempotent second stop must not double-free.
    srv.stop()
    assert freed == [0x1111]
    assert srv._p_sd is None
    assert srv._sa is None

    # Restart rebuilds a fresh handle rather than reusing the freed descriptor.
    srv.start()
    assert srv._p_sd is not None and srv._p_sd.value == 0x2222
    assert srv._sa is not None and srv._sa.lpSecurityDescriptor == 0x2222
    assert len(seen_sddl) == 2

    srv.stop()
    assert freed == [0x1111, 0x2222]
    assert srv._p_sd is None
    assert srv._sa is None


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SDDL API requires Windows")
def test_reinit_security_descriptor_frees_previous_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_sddl_allocator(monkeypatch, [0x3333, 0x4444])
    freed: list[int] = []
    monkeypatch.setattr(
        ipc_server_mod.kernel32,
        "LocalFree",
        lambda ptr: (freed.append(ptr.value if hasattr(ptr, "value") else ptr) or 0),
    )

    srv = NamedPipeServer(core_service=_make_stub_core(), pipe_name=r"\\.\pipe\caelus-test-pass-i-reinit")
    srv._init_security_descriptor()
    assert srv._p_sd is not None and srv._p_sd.value == 0x3333

    srv._init_security_descriptor()
    assert freed == [0x3333]
    assert srv._p_sd is not None and srv._p_sd.value == 0x4444

    srv.stop()
    assert freed == [0x3333, 0x4444]
    assert srv._p_sd is None
    assert srv._sa is None


@pytest.mark.asyncio
async def test_playback_worker_logs_on_playback_start_error_and_completes_queue(
    caplog: pytest.LogCaptureFixture,
) -> None:
    vp = _make_voice_pipeline()
    calls = {"n": 0}
    played: list[bytes] = []

    def flaky_start() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("ui callback boom")

    vp.on_playback_start = flaky_start
    vp.on_audio_chunk = lambda data: played.append(data)

    with caplog.at_level(logging.WARNING, logger="caelus.speech.pipeline"):
        await vp.enqueue_audio(b"\x01\x02")
        await vp.enqueue_audio(b"\x03\x04")
        await asyncio.wait_for(vp.wait_for_playback(), timeout=2.0)

    try:
        assert played == [b"\x01\x02", b"\x03\x04"]
        assert vp._audio_queue is not None and vp._audio_queue._unfinished_tasks == 0
        assert any("ui callback boom" in rec.message for rec in caplog.records)
    finally:
        await vp.stop_playback()


class _CustomBaseError(BaseException):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("exc_cls", [_CustomBaseError, asyncio.CancelledError])
async def test_playback_worker_on_playback_start_base_exception_calls_task_done(
    exc_cls: type[BaseException],
) -> None:
    vp = _make_voice_pipeline()

    async def failing_start() -> None:
        raise exc_cls("fatal callback")

    vp.on_playback_start = failing_start
    vp.on_audio_chunk = lambda data: None

    await vp.enqueue_audio(b"\x01\x02")
    assert vp._playback_task is not None
    done, _ = await asyncio.wait({vp._playback_task}, timeout=2.0)
    assert vp._playback_task in done

    assert vp._audio_queue is not None and vp._audio_queue._unfinished_tasks == 0
    await asyncio.wait_for(vp.wait_for_playback(), timeout=1.0)
    if exc_cls is asyncio.CancelledError:
        assert vp._is_playing_audio is False
    else:
        with pytest.raises(_CustomBaseError):
            vp._playback_task.result()
