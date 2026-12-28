"""Offline unit tests for Pass M: audio capture locking, EventTrigger ReDoS/redaction, and Piper isolation."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import caelus.speech.audio_capture as audio_capture_mod
from caelus.automation.event_triggers import EventTriggerEngine, OSEvent, TriggerRule
from caelus.protocols import AudioDeviceError
from caelus.speech.audio_capture import PushToTalkCapture
from caelus.speech.tts_providers import PiperTTSProvider


def test_audio_capture_no_lock_inversion_in_start_and_on_level(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice

    level_lock_ok = threading.Event()
    level_calls: List[float] = []
    cap_holder: List[PushToTalkCapture] = []

    def on_level(lvl: float) -> None:
        level_calls.append(lvl)
        cap = cap_holder[0]
        def grab_lock() -> None:
            acquired = cap._lock.acquire(timeout=1.0)
            if acquired:
                cap._lock.release()
                level_lock_ok.set()
        helper = threading.Thread(target=grab_lock, daemon=True)
        helper.start()
        helper.join(timeout=1.2)

    class CallbackInStartStream:
        def __init__(self, *args: Any, callback: Any = None, **kwargs: Any) -> None:
            self.callback = callback
            self.closed = False

        def start(self) -> None:
            def emitter() -> None:
                chunk = np.full((512, 1), 1000, dtype=np.int16)
                for _ in range(3):
                    self.callback(chunk, 512, None, None)

            th = threading.Thread(target=emitter, daemon=True)
            th.start()
            th.join(timeout=1.5)

        def stop(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(sounddevice, "InputStream", CallbackInStartStream)
    cap = PushToTalkCapture(sample_rate=16000, block_size=512, on_level=on_level)
    cap_holder.append(cap)
    try:
        t0 = time.perf_counter()
        cap.start_recording()
        assert (time.perf_counter() - t0) < 2.0
        assert len(level_calls) == 1
        assert level_lock_ok.is_set()
        assert cap.is_recording()
    finally:
        cap.close()


def test_audio_capture_start_failure_closes_stream_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice

    closed_count = 0

    class BusyStream:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("device busy")

        def stop(self) -> None:
            pass

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr(sounddevice, "InputStream", BusyStream)
    cap = PushToTalkCapture(sample_rate=16000, block_size=512)
    try:
        with pytest.raises(AudioDeviceError, match="device busy"):
            cap.start_recording()
        assert closed_count == 1
        assert not cap.is_recording()
        assert cap._stream is None
        assert cap._buffered_bytes == 0
    finally:
        cap.close()


def test_audio_capture_concurrent_stop_during_start_closes_late_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice

    in_start = threading.Event()
    release_start = threading.Event()
    created: List[Any] = []

    class SlowStartStream:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.stopped = False
            self.closed = False
            created.append(self)

        def start(self) -> None:
            in_start.set()
            release_start.wait(timeout=2.0)

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(sounddevice, "InputStream", SlowStartStream)
    cap = PushToTalkCapture(sample_rate=16000, block_size=512)
    errors: List[BaseException] = []

    def starter() -> None:
        try:
            cap.start_recording()
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=starter, daemon=True)
    th.start()
    try:
        assert in_start.wait(timeout=1.5)
        cap.stop_recording()
        release_start.set()
        th.join(timeout=2.0)
        assert not th.is_alive()
        assert errors == []
        assert len(created) == 1
        assert created[0].closed is True
        assert cap._stream is None
        assert not cap.is_recording()
    finally:
        release_start.set()
        cap.close()


@pytest.mark.asyncio
async def test_audio_capture_overlapping_consumer_and_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice

    class DummyStream:
        def __init__(self, *args: Any, callback: Any = None, **kwargs: Any) -> None:
            self.callback = callback
            self.closed = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(sounddevice, "InputStream", DummyStream)
    monkeypatch.setattr(audio_capture_mod, "_MAX_CAPTURE_BYTES", 2048)

    cap = PushToTalkCapture(sample_rate=16000, block_size=512)
    gen1 = cap.stream_chunks()
    try:
        chunk_bytes = np.zeros((512, 1), dtype=np.int16).tobytes()  # 1024 bytes
        pending = asyncio.create_task(gen1.__anext__())
        await asyncio.sleep(0.02)
        first_queue = cap._chunk_queue
        assert first_queue is not None

        gen2 = cap.stream_chunks()
        with pytest.raises(RuntimeError, match="already active"):
            await gen2.__anext__()
        assert cap._chunk_queue is first_queue

        # Emit 4 chunks (4096 bytes); buffer must cap at 2048 bytes.
        for _ in range(4):
            cap._audio_callback(chunk_bytes, 512, None, None)

        received = await asyncio.wait_for(pending, timeout=1.0)
        assert len(received) == 1024
        assert cap._buffered_bytes == 2048
        assert len(cap._chunks) == 2
    finally:
        await gen1.aclose()
        cap.close()


def test_event_triggers_redos_safety_and_valid_regexes() -> None:
    catastrophic = [
        r"^(a+)+$",
        r"([a-z]+)*$",
        r"(a|aa)+$",
        r"(a?){30}a{30}",
        r".*.*.*x",
    ]
    rules = [
        TriggerRule(
            rule_id=f"bad_{idx}",
            name=f"bad_{idx}",
            event_kind="build_failed",
            pattern=pat,
            cooldown_seconds=60.0,
        )
        for idx, pat in enumerate(catastrophic)
    ]
    engine = EventTriggerEngine(rules=rules, clock=lambda: 10.0)
    ev = OSEvent(kind="build_failed", source_app="term", window_title="", summary="a" * 500 + "!")
    t0 = time.perf_counter()
    assert engine.evaluate(ev) == []
    assert (time.perf_counter() - t0) < 0.5

    valid_rules = [
        TriggerRule(rule_id="rust", name="rust", event_kind="build_failed", pattern=r"error\[E\d+\]"),
        TriggerRule(rule_id="alt", name="alt", event_kind="build_failed", pattern=r"pytest|cargo"),
        TriggerRule(rule_id="seq", name="seq", event_kind="build_failed", pattern=r"error\s+\w+\s+\d+"),
    ]
    engine_ok = EventTriggerEngine(rules=valid_rules, clock=lambda: 20.0)
    ev_ok = OSEvent(
        kind="build_failed",
        source_app="term",
        window_title="",
        summary="cargo failed with error[E0382] and error code 42",
    )
    matched = {act.rule_id for act in engine_ok.evaluate(ev_ok)}
    assert matched == {"rust", "alt", "seq"}


def test_event_triggers_redact_before_truncate_and_nonfinite_cooldown() -> None:
    secret_tail = "sk-live-secret1234567890abcdef"
    summary = ("x" * 1190) + f"Bearer {secret_tail}"
    rule = TriggerRule(
        rule_id="redact_rule",
        name="redact",
        event_kind="build_failed",
        pattern="",
        prompt_template="Msg: {summary}",
        cooldown_seconds=float("nan"),
    )
    engine = EventTriggerEngine(rules=[rule], clock=lambda: 100.0)
    ev = OSEvent(kind="build_failed", source_app="term", window_title="", summary=summary)

    first = engine.evaluate(ev)
    assert len(first) == 1
    assert "sk-" not in first[0].event.summary
    assert "sk-live" not in first[0].event.summary
    assert "sk-" not in first[0].prompt
    assert "[REDACTED]" in first[0].event.summary

    # NaN cooldown must fall back safely (not 0.0) and suppress immediate duplicate fire.
    assert engine.evaluate(ev) == []


def test_piper_resolve_binary_blocks_cwd_hijack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoy_exe = tmp_path / "piper.exe"
    decoy_exe.write_bytes(b"MZ")
    decoy_bat = tmp_path / "piper.bat"
    decoy_bat.write_bytes(b"@echo off")
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    fake_model = tmp_path / "voice.onnx"
    fake_model.write_bytes(b"model")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    for path_val in ("", ".", str(tmp_path)):
        monkeypatch.setenv("PATH", path_val)
        provider = PiperTTSProvider(binary_path="piper", model_path=str(fake_model))
        assert provider._resolve_binary() is None


def test_piper_synthesize_sanitizes_env_and_uses_model_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "bin" / "piper.exe"
    fake_bin.parent.mkdir()
    fake_bin.write_bytes(b"MZ")
    fake_model = tmp_path / "models" / "voice.onnx"
    fake_model.parent.mkdir()
    fake_model.write_bytes(b"model")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test-secret")
    seen: Dict[str, Any] = {}

    def fake_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"RIFFWAV", stderr=b"")

    provider = PiperTTSProvider(binary_path=str(fake_bin), model_path=str(fake_model), runner=fake_runner)
    res = provider.synthesize("hello world")
    assert res.audio_bytes == b"RIFFWAV"
    env = seen["kwargs"]["env"]
    assert "OPENROUTER_API_KEY" not in env
    assert "GOOGLE_API_KEY" not in env
    assert seen["kwargs"]["cwd"] == str(fake_model.resolve().parent)


def test_piper_run_subprocess_bounded_stdout_and_timeout(tmp_path: Path) -> None:
    provider = PiperTTSProvider(binary_path=sys.executable, model_path=str(tmp_path / "m.onnx"))
    safe_env = {"PATH": str(Path(sys.executable).parent)}

    oversized_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(b'A' * 200000); sys.stdout.buffer.flush()",
    ]
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="maximum size"):
        provider._run_piper_subprocess(
            oversized_cmd,
            b"",
            env=safe_env,
            cwd=str(tmp_path),
            timeout_s=5.0,
            max_audio_bytes=1024,
        )
    assert (time.perf_counter() - t0) < 3.0

    sleep_cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    t1 = time.perf_counter()
    with pytest.raises(subprocess.TimeoutExpired):
        provider._run_piper_subprocess(
            sleep_cmd,
            b"",
            env=safe_env,
            cwd=str(tmp_path),
            timeout_s=0.3,
            max_audio_bytes=1024,
        )
    assert (time.perf_counter() - t1) < 3.0
