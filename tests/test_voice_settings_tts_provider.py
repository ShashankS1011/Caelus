"""Offline unit tests for persistent pluggable tts_provider settings and runtime routing."""

from __future__ import annotations

import asyncio
import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from caelus.config import SpeechConfig
from caelus.core.service import CaelusCoreService, _decode_wav_to_int16
from caelus.speech.tts_providers import TTSSynthesisResult


def _make_wav_bytes(sample_rate: int = 22050, channels: int = 1, frames: int = 64) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x01" * (frames * channels))
    return buf.getvalue()


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> CaelusCoreService:
    monkeypatch.setattr("caelus.speech.stt.is_whisper_model_cached", lambda _size: False)
    monkeypatch.setattr("caelus.speech.stt.is_cuda_available", lambda: False)
    svc = CaelusCoreService.__new__(CaelusCoreService)
    svc.cfg = SimpleNamespace(speech=SpeechConfig())
    svc._tts_registry = None
    svc._voice_status_cache = None
    svc.saves = 0  # type: ignore[attr-defined]

    def _save() -> None:
        svc.saves += 1  # type: ignore[attr-defined]

    svc._save_config = _save
    return svc


def test_speech_config_tts_provider_defaults() -> None:
    sp = SpeechConfig()
    assert sp.tts_provider == "builtin"
    assert sp.piper_binary_path == "piper"
    assert sp.piper_model_path == ""
    assert sp.cosyvoice_host == "127.0.0.1"
    assert sp.cosyvoice_port == 50000


def test_get_voice_settings_exposes_provider_fields_and_legacy_fallback(service: CaelusCoreService) -> None:
    res = service.get_voice_settings()
    assert res["tts_provider"] == "builtin"
    assert res["tts_providers"] == ["builtin", "piper", "cosyvoice"]
    assert res["piper_binary_path"] == "piper"
    assert res["piper_model_path"] == ""
    assert res["cosyvoice_host"] == "127.0.0.1"
    assert res["cosyvoice_port"] == 50000

    legacy_cfg = SimpleNamespace(
        tts_voice="af_heart",
        tts_speed=1.0,
        stt_model_size="base",
        stt_device="cpu",
    )
    service.cfg = SimpleNamespace(speech=legacy_cfg)
    legacy_res = service.get_voice_settings()
    assert legacy_res["tts_provider"] == "builtin"
    assert legacy_res["tts_providers"] == ["builtin", "piper", "cosyvoice"]
    assert legacy_res["piper_binary_path"] == "piper"
    assert legacy_res["piper_model_path"] == ""
    assert legacy_res["cosyvoice_host"] == "127.0.0.1"
    assert legacy_res["cosyvoice_port"] == 50000


def test_update_voice_settings_persists_invalidates_and_validates_atomically(service: CaelusCoreService) -> None:
    sentinel = object()
    service._tts_registry = sentinel
    service._voice_status_cache = {"ok": True}

    res = service.update_voice_settings(
        {
            "tts_provider": "PIPER",
            "piper_binary_path": "  /opt/piper  ",
            "piper_model_path": "  /models/en.onnx  ",
            "cosyvoice_host": "LOCALHOST",
            "cosyvoice_port": 50005,
        }
    )
    assert service.saves == 1  # type: ignore[attr-defined]
    assert res["tts_provider"] == "piper"
    assert res["piper_binary_path"] == "/opt/piper"
    assert res["piper_model_path"] == "/models/en.onnx"
    assert res["cosyvoice_host"] == "localhost"
    assert res["cosyvoice_port"] == 50005
    assert service._tts_registry is None
    assert service._voice_status_cache is None

    # Invalid updates must raise and leave persisted state untouched.
    before = service.get_voice_settings()
    with pytest.raises(ValueError, match="tts_provider"):
        service.update_voice_settings({"tts_provider": "elevenlabs", "piper_model_path": "/bad.onnx"})
    with pytest.raises(ValueError, match="loopback"):
        service.update_voice_settings({"cosyvoice_host": "8.8.8.8", "tts_provider": "cosyvoice"})
    with pytest.raises(ValueError, match="cosyvoice_port"):
        service.update_voice_settings({"cosyvoice_port": 70000, "tts_provider": "cosyvoice"})
    with pytest.raises(ValueError, match="cosyvoice_port"):
        service.update_voice_settings({"cosyvoice_port": True})
    assert service.saves == 1  # type: ignore[attr-defined]
    assert service.get_voice_settings() == before


def test_list_tts_providers_uses_piper_model_path_not_kokoro_path(
    service: CaelusCoreService,
    tmp_path: Path,
) -> None:
    kokoro_model = tmp_path / "kokoro.onnx"
    kokoro_model.write_bytes(b"kokoro")
    piper_model = tmp_path / "piper_voice.onnx"
    piper_model.write_bytes(b"piper")
    piper_bin = tmp_path / "piper.exe"
    piper_bin.write_bytes(b"bin")

    # Kokoro model alone must NOT make Piper appear available.
    service.cfg.speech.tts_model_path = str(kokoro_model)
    service.cfg.speech.piper_binary_path = str(piper_bin)
    service.cfg.speech.piper_model_path = ""
    listed = service.list_tts_providers()
    assert listed["active_provider"] == "builtin"
    piper_entry = next(p for p in listed["providers"] if p["name"] == "piper")
    assert piper_entry["available"] is False

    # Updating piper_model_path invalidates cache and immediately flips availability.
    service.update_voice_settings({"tts_provider": "piper", "piper_model_path": str(piper_model)})
    listed_after = service.list_tts_providers()
    assert listed_after["active_provider"] == "piper"
    piper_entry_after = next(p for p in listed_after["providers"] if p["name"] == "piper")
    assert piper_entry_after["available"] is True


def test_speak_test_piper_native_sample_rate_and_non_numeric_voice(
    service: CaelusCoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service.cfg.speech.tts_provider = "piper"
    service.cfg.speech.tts_voice = "af_heart"
    service.cfg.speech.tts_speed = 1.1

    seen: Dict[str, Any] = {}
    wav_22k = _make_wav_bytes(sample_rate=22050, channels=1, frames=48)

    class _FakePiper:
        name = "piper"

        def is_available(self) -> bool:
            return True

        def synthesize(self, text: str, voice_id: str = "", speed: float = 1.0) -> TTSSynthesisResult:
            seen["text"] = text
            seen["voice_id"] = voice_id
            seen["speed"] = speed
            return TTSSynthesisResult(
                audio_bytes=wav_22k,
                mime_type="audio/wav",
                provider_used="piper",
                voice_id=voice_id or "default",
            )

    service._tts_registry = SimpleNamespace(get_provider=lambda name: _FakePiper() if name == "piper" else None)

    played: List[Dict[str, Any]] = []

    class _FakeSD:
        @staticmethod
        def play(arr: Any, samplerate: int = 0, device: Any = None, blocking: bool = False) -> None:
            played.append({"len": len(arr), "samplerate": samplerate, "device": device, "blocking": blocking})

    monkeypatch.setitem(sys.modules, "sounddevice", _FakeSD())

    res = asyncio.run(service.speak_test("Test piper"))
    assert res["ok"] is True
    assert res["provider_used"] == "piper"
    assert res["fallback_used"] is False
    assert res["detail"] == ""
    assert seen["voice_id"] == ""  # Kokoro voice name stripped for Piper
    assert seen["speed"] == 1.1
    assert played == [{"len": 48, "samplerate": 22050, "device": None, "blocking": True}]


def test_speak_test_falls_back_gracefully_when_provider_unavailable(
    service: CaelusCoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service.cfg.speech.tts_provider = "cosyvoice"

    class _FakeUnavailable:
        name = "cosyvoice"

        def is_available(self) -> bool:
            return False

    service._tts_registry = SimpleNamespace(
        get_provider=lambda name: _FakeUnavailable() if name == "cosyvoice" else None
    )

    class _FakeTTS:
        def __init__(self, **kwargs: Any) -> None:
            self.sample_rate = int(kwargs.get("sample_rate") or 24000)

        async def synthesize_stream(self, _text: str):
            yield b"\x00\x00" * 16

    monkeypatch.setattr("caelus.speech.tts.TextToSpeech", _FakeTTS)
    played: List[int] = []

    class _FakeSD:
        @staticmethod
        def play(_arr: Any, samplerate: int = 0, device: Any = None, blocking: bool = False) -> None:
            played.append(samplerate)

    monkeypatch.setitem(sys.modules, "sounddevice", _FakeSD())

    res = asyncio.run(service.speak_test("Fallback check"))
    assert res["ok"] is True
    assert res["provider_used"] == "builtin"
    assert res["fallback_used"] is True
    assert "cosyvoice" in res["detail"].lower()
    assert played == [24000]


def test_decode_wav_to_int16_handles_stereo_and_rejects_invalid() -> None:
    stereo = _make_wav_bytes(sample_rate=16000, channels=2, frames=10)
    pcm, sr = _decode_wav_to_int16(stereo)
    assert sr == 16000
    assert len(pcm) == 20  # 10 mono int16 samples

    with pytest.raises(ValueError, match="Empty WAV"):
        _decode_wav_to_int16(b"")
    with pytest.raises(ValueError, match="Invalid WAV"):
        _decode_wav_to_int16(b"not-a-wav")
