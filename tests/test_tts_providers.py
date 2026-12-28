"""Offline unit tests for pluggable TTS providers and companion fallback registry."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from caelus.speech.tts_providers import (
    BuiltinTTSProvider,
    CosyVoiceTTSProvider,
    PiperTTSProvider,
    TTSProviderRegistry,
    TTSVoiceProfile,
)


def test_registry_lists_providers_and_routes_companion_profiles() -> None:
    calls: List[Dict[str, Any]] = []

    def _builtin_synth(text: str, voice_id: str, speed: float) -> bytes:
        calls.append({"text": text, "voice_id": voice_id, "speed": speed})
        return f"WAV:{voice_id}:{text}".encode("utf-8")

    reg = TTSProviderRegistry(providers=[BuiltinTTSProvider(synth_fn=_builtin_synth)])
    assert reg.list_providers() == [{"name": "builtin", "available": True}]

    for cid in ("satura", "thena", "luna", "orbita"):
        res = reg.synthesize_for_companion(cid, f"hi {cid}")
        assert res.provider_used == "builtin"
        assert res.fallback_used is False
        assert res.mime_type == "audio/wav"
        assert res.audio_bytes.startswith(b"WAV:")

    assert len(calls) == 4
    assert len({c["voice_id"] for c in calls}) == 4


def test_piper_provider_availability_no_window_and_synthesis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "piper.exe"
    fake_bin.write_bytes(b"")
    fake_model = tmp_path / "voice.onnx"
    fake_model.write_bytes(b"model")

    missing = PiperTTSProvider(binary_path=str(fake_bin), model_path=str(tmp_path / "missing.onnx"))
    assert missing.is_available() is False

    seen: Dict[str, Any] = {}

    def _fake_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"RIFFWAVE", stderr=b"")

    monkeypatch.setattr(sys, "platform", "win32")
    piper = PiperTTSProvider(
        binary_path=str(fake_bin),
        model_path=str(fake_model),
        runner=_fake_runner,
    )
    assert piper.is_available() is True

    res = piper.synthesize("hello piper", voice_id="2", speed=1.25)
    assert res.audio_bytes == b"RIFFWAVE"
    assert res.provider_used == "piper"
    assert res.mime_type == "audio/wav"
    assert "--model" in seen["cmd"]
    assert str(fake_model) in seen["cmd"]
    assert "--output_file" in seen["cmd"]
    assert "-" in seen["cmd"]
    assert "--speaker" in seen["cmd"]
    assert "2" in seen["cmd"]
    assert seen["kwargs"]["input"] == b"hello piper"
    assert seen["kwargs"].get("creationflags") == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def test_cosyvoice_loopback_guard_and_synthesis() -> None:
    for bad_host in ("0.0.0.0", "192.168.1.50", "example.com"):
        with pytest.raises(ValueError):
            CosyVoiceTTSProvider(host=bad_host, allow_remote=False)

    remote = CosyVoiceTTSProvider(host="example.com", allow_remote=True, transport=lambda *a: True)
    assert remote.base_url == "http://example.com:50000"

    seen: Dict[str, Any] = {}

    def _fake_transport(method: str, url: str, payload: bytes | None, timeout: float):
        if method == "GET":
            return True
        seen["method"] = method
        seen["url"] = url
        seen["payload"] = json.loads((payload or b"{}").decode("utf-8"))
        seen["timeout"] = timeout
        return (200, b"RIFFCOSY")

    cv = CosyVoiceTTSProvider(host="127.0.0.1", port=50001, default_speaker="satura", transport=_fake_transport)
    assert cv.is_available() is True
    res = cv.synthesize("hello cosy", voice_id="luna", speed=1.1)
    assert res.audio_bytes == b"RIFFCOSY"
    assert res.provider_used == "cosyvoice"
    assert res.voice_id == "luna"
    assert seen["method"] == "POST"
    assert seen["url"] == "http://127.0.0.1:50001/inference_sft"
    assert seen["payload"] == {"tts_text": "hello cosy", "spk_id": "luna", "speed": 1.1}


def test_registry_falls_back_to_builtin_when_optional_provider_unavailable_or_fails(tmp_path: Path) -> None:
    builtin = BuiltinTTSProvider(synth_fn=lambda text, vid, spd: b"BUILTIN_WAV")
    unavailable_piper = PiperTTSProvider(binary_path="missing-piper-bin", model_path=str(tmp_path / "none.onnx"))

    def _failing_transport(method: str, url: str, payload: bytes | None, timeout: float):
        if method == "GET":
            return True
        raise RuntimeError("inference crashed")

    crashing_cv = CosyVoiceTTSProvider(host="localhost", transport=_failing_transport)
    reg = TTSProviderRegistry(providers=[builtin, unavailable_piper, crashing_cv])
    reg.set_profile(TTSVoiceProfile(companion_id="satura", provider="piper", voice_id="af_bella"))
    reg.set_profile(TTSVoiceProfile(companion_id="orbita", provider="cosyvoice", voice_id="orb"))

    r1 = reg.synthesize_for_companion("satura", "test unavailable")
    assert r1.provider_used == "builtin"
    assert r1.fallback_used is True
    assert r1.audio_bytes == b"BUILTIN_WAV"
    assert "unavailable" in r1.detail

    r2 = reg.synthesize_for_companion("orbita", "test crash")
    assert r2.provider_used == "builtin"
    assert r2.fallback_used is True
    assert r2.audio_bytes == b"BUILTIN_WAV"
    assert "inference crashed" in r2.detail
