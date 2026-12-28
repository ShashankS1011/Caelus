"""Offline unit tests for Pass I2 voice latency streaming, concurrent TTS queue, Piper PTT routing, and Kokoro offloading."""

from __future__ import annotations

import asyncio
import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from caelus.config import CaelusConfig
from caelus.core.service import CaelusCoreService
from caelus.speech import tts as tts_mod
from caelus.speech.pipeline import VoicePipeline
from caelus.speech.tts import TextToSpeech
from caelus.speech.tts_providers import TTSSynthesisResult


def _make_wav_bytes(sample_rate: int = 22050, frames: int = 64) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_run_ptt_capture_clause_splitting_and_concurrent_tts(tmp_path: Path) -> None:
    """First 4+ word clause starts TTS immediately and slow TTS does not block LLM streaming."""
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc._ptt_active = False

    timeline: List[str] = []
    first_tts_started = asyncio.Event()
    allow_tts_finish = asyncio.Event()

    class _SlowFakeTTS:
        async def synthesize_stream(self, text: str):
            timeline.append(f"tts_start:{text}")
            if not first_tts_started.is_set():
                first_tts_started.set()
                await allow_tts_finish.wait()
            yield b"\x00\x00" * 16

    class _FakeVP:
        def __init__(self) -> None:
            self.capture = None
            self.tts = _SlowFakeTTS()
            self.enqueued: List[bytes] = []

        async def listen_and_transcribe(self, timeout_sec: float = 10.0) -> str:
            return "hello"

        async def enqueue_audio(self, chunk: bytes, sample_rate: Optional[int] = None) -> None:
            self.enqueued.append(chunk)

        async def wait_for_playback(self) -> None:
            return None

    fake_vp = _FakeVP()
    svc._voice_pipeline = fake_vp

    async def _fake_dispatch_turn(session_id: str, prompt: str):
        timeline.append("llm_chunk_1")
        yield SimpleNamespace(text="Well hello there friend, ")
        # Wait briefly so the background TTS worker starts on the first comma clause
        await asyncio.wait_for(first_tts_started.wait(), timeout=1.0)
        timeline.append("llm_chunk_2")
        yield SimpleNamespace(text="this continues right away — ")
        timeline.append("llm_done")
        # Release slow TTS only after LLM finishes streaming all chunks
        allow_tts_finish.set()
        yield SimpleNamespace(text="without waiting.")

    with (
        patch.object(svc, "dispatch_turn", side_effect=_fake_dispatch_turn),
        patch("caelus.speech.voice_commands.VoiceCommandRouter.try_execute", return_value=None),
    ):
        await svc._run_ptt_capture("voice-ptt-concurrent")

    assert timeline[0] == "llm_chunk_1"
    assert timeline[1] == "tts_start:Well hello there friend,"
    assert timeline.index("llm_chunk_2") < timeline.index("tts_start:this continues right away —")
    assert timeline.index("llm_done") < timeline.index("tts_start:without waiting.")
    assert len(fake_vp.enqueued) == 3


@pytest.mark.asyncio
async def test_run_ptt_capture_routes_piper_native_sr_and_falls_back_on_error(tmp_path: Path) -> None:
    """Active Piper provider synthesizes at 22050 Hz and falls back to built-in TTS on failure."""
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    cfg.speech.tts_provider = "piper"
    cfg.speech.tts_voice = "af_heart"
    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc._ptt_active = False

    wav_22k = _make_wav_bytes(sample_rate=22050, frames=32)
    piper_calls: List[Tuple[str, str, float]] = []
    builtin_calls: List[str] = []
    enqueued: List[Tuple[bytes, Optional[int]]] = []

    class _FakePiper:
        def __init__(self, should_fail: bool = False) -> None:
            self.should_fail = should_fail

        def is_available(self) -> bool:
            return True

        def synthesize(self, text: str, voice_id: str = "", speed: float = 1.0) -> TTSSynthesisResult:
            piper_calls.append((text, voice_id, speed))
            if self.should_fail:
                raise RuntimeError("piper crashed")
            return TTSSynthesisResult(
                audio_bytes=wav_22k,
                mime_type="audio/wav",
                provider_used="piper",
                voice_id=voice_id or "default",
            )

    class _FakeBuiltinTTS:
        async def synthesize_stream(self, text: str):
            builtin_calls.append(text)
            yield b"\x02\x00" * 10

    class _FakeVP:
        def __init__(self) -> None:
            self.capture = None
            self.tts = _FakeBuiltinTTS()

        async def listen_and_transcribe(self, timeout_sec: float = 10.0) -> str:
            return "test piper"

        async def enqueue_audio(self, chunk: bytes, sample_rate: Optional[int] = None) -> None:
            enqueued.append((chunk, sample_rate))

        async def wait_for_playback(self) -> None:
            return None

    svc._voice_pipeline = _FakeVP()
    svc._tts_registry = SimpleNamespace(get_provider=lambda name: _FakePiper(False) if name == "piper" else None)

    async def _one_sentence(session_id: str, prompt: str):
        yield SimpleNamespace(text="Hello **from** Piper.")

    with (
        patch.object(svc, "dispatch_turn", side_effect=_one_sentence),
        patch("caelus.speech.voice_commands.VoiceCommandRouter.try_execute", return_value=None),
    ):
        await svc._run_ptt_capture("voice-ptt-piper")

    assert piper_calls == [("Hello from Piper.", "", 1.0)]
    assert builtin_calls == []
    assert enqueued == [(b"\x01\x00" * 32, 22050)]

    # Now verify graceful fallback to built-in synthesize_stream when Piper raises
    enqueued.clear()
    svc._tts_registry = SimpleNamespace(get_provider=lambda name: _FakePiper(True) if name == "piper" else None)
    with (
        patch.object(svc, "dispatch_turn", side_effect=_one_sentence),
        patch("caelus.speech.voice_commands.VoiceCommandRouter.try_execute", return_value=None),
    ):
        await svc._run_ptt_capture("voice-ptt-piper-fallback")

    assert builtin_calls == ["Hello **from** Piper."]
    assert enqueued == [(b"\x02\x00" * 10, None)]


@pytest.mark.asyncio
async def test_run_ptt_capture_passes_chat_mode_when_supported_and_handles_minimal_mock(tmp_path: Path) -> None:
    """Passes chat_mode='chat' when dispatch_turn accepts it; skips cleanly for minimal mocks."""
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)
    svc._ptt_active = False

    class _FakeVP:
        capture = None

        async def listen_and_transcribe(self, timeout_sec: float = 10.0) -> str:
            return "quick question"

        async def speak(self, text: str) -> None:
            return None

    svc._voice_pipeline = _FakeVP()
    seen_chat_modes: List[Optional[str]] = []

    async def _full_dispatch(session_id: str, prompt: str, chat_mode: Optional[str] = None):
        seen_chat_modes.append(chat_mode)
        yield SimpleNamespace(text="Sure.")

    with (
        patch.object(svc, "dispatch_turn", side_effect=_full_dispatch),
        patch("caelus.speech.voice_commands.VoiceCommandRouter.try_execute", return_value=None),
    ):
        await svc._run_ptt_capture("voice-ptt-mode")
    assert seen_chat_modes == ["chat"]

    minimal_calls: List[Tuple[str, str]] = []

    async def _minimal_dispatch(session_id: str, prompt: str):
        minimal_calls.append((session_id, prompt))
        yield SimpleNamespace(text="Minimal reply.")

    with (
        patch.object(svc, "dispatch_turn", side_effect=_minimal_dispatch),
        patch("caelus.speech.voice_commands.VoiceCommandRouter.try_execute", return_value=None),
    ):
        await svc._run_ptt_capture("voice-ptt-minimal")
    assert minimal_calls == [("voice-ptt-minimal", "quick question")]


@pytest.mark.asyncio
async def test_voice_pipeline_enqueue_audio_switches_native_sample_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """OutputStream opens at 22050 Hz for Piper PCM and reopens at 24000 Hz for Kokoro PCM."""
    created_streams: List[Dict[str, Any]] = []

    class _FakeOutputStream:
        def __init__(self, samplerate: int, channels: int, dtype: str, device: Any = None) -> None:
            self.record: Dict[str, Any] = {
                "samplerate": samplerate,
                "channels": channels,
                "dtype": dtype,
                "device": device,
                "written": 0,
                "closed": False,
            }
            created_streams.append(self.record)

        def start(self) -> None:
            pass

        def write(self, block: Any) -> None:
            self.record["written"] += len(block)

        def stop(self) -> None:
            pass

        def close(self) -> None:
            self.record["closed"] = True

    fake_sd = SimpleNamespace(OutputStream=_FakeOutputStream, stop=lambda: None)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    vp = VoicePipeline(
        stt=SimpleNamespace(),
        tts=SimpleNamespace(sample_rate=24000),
        gateway=SimpleNamespace(),
        capture=SimpleNamespace(),
        vad=SimpleNamespace(),
    )
    pcm = b"\x00\x00" * 16
    await vp.enqueue_audio(pcm, sample_rate=22050)
    await vp.enqueue_audio(pcm, sample_rate=24000)
    await vp.wait_for_playback()
    await vp.stop_playback()

    assert [s["samplerate"] for s in created_streams] == [22050, 24000]
    assert all(s["written"] == 16 and s["closed"] for s in created_streams)


@pytest.mark.asyncio
async def test_tts_offloads_cold_kokoro_load_and_finds_nested_piper_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold _get_kokoro runs through asyncio.to_thread and nested piper.exe is detected."""
    to_thread_calls: List[Any] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(func)
        return await real_to_thread(func, *args, **kwargs)

    class _FakeKokoro:
        async def create_stream(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            yield (np.zeros(12, dtype=np.float32), 24000)

    tts = TextToSpeech(engine="kokoro")
    try:
        monkeypatch.setattr(tts, "_get_kokoro", lambda: _FakeKokoro())
        monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

        chunks_cold = [c async for c in tts.synthesize_stream("Cold start.")]
        assert len(chunks_cold) == 1
        assert to_thread_calls == [tts._get_kokoro]

        # When already cached, asyncio.to_thread is not invoked again.
        to_thread_calls.clear()
        tts._kokoro_instance = _FakeKokoro()
        chunks_warm = [c async for c in tts.synthesize_stream("Warm start.")]
        assert len(chunks_warm) == 1
        assert to_thread_calls == []
    finally:
        tts.close()

    nested_piper = tmp_path / ".caelus" / "models" / "piper" / "bin" / "piper" / "piper.exe"
    nested_piper.parent.mkdir(parents=True)
    nested_piper.write_bytes(b"MZ")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(tts_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        "caelus.config.get_config",
        lambda: SimpleNamespace(speech=SimpleNamespace(piper_binary_path="piper", piper_model_path="")),
    )
    found = tts_mod._find_piper_binary_path()
    assert found == nested_piper.resolve()


@pytest.mark.asyncio
async def test_speak_test_reuses_cached_builtin_tts_and_clears_on_settings_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """speak_test reuses built-in TextToSpeech across calls and clears cache on update_voice_settings."""
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    cfg.speech.tts_provider = "builtin"
    svc = CaelusCoreService(cfg=cfg, enforce_mutex=False)

    created: List[Any] = []

    class _FakeTTS:
        def __init__(self, **kwargs: Any) -> None:
            self.voice = kwargs.get("voice")
            self.speed = kwargs.get("speed")
            self.sample_rate = int(kwargs.get("sample_rate") or 24000)
            created.append(self)

        async def synthesize_stream(self, _text: str):
            yield b"\x00\x00" * 8

    monkeypatch.setattr("caelus.speech.tts.TextToSpeech", _FakeTTS)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(play=lambda *a, **kw: None))
    monkeypatch.setattr(svc, "_save_config", lambda: None)

    await svc.speak_test("One", voice="af_heart", speed=1.0)
    await svc.speak_test("Two", voice="am_michael", speed=1.2)
    assert len(created) == 1
    assert created[0].voice == "am_michael"
    assert created[0].speed == 1.2

    svc.update_voice_settings({"tts_speed": 1.1})
    assert svc._speak_test_tts is None

    await svc.speak_test("Three", voice="af_heart", speed=1.1)
    assert len(created) == 2
