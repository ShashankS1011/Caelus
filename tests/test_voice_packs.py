"""Offline unit tests for opt-in voice pack catalog, security, and IPC/service wiring."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import zipfile

import httpx
import pytest

from caelus.config import SpeechConfig
from caelus.core.service import CaelusCoreService
from caelus.speech import voice_packs


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CaelusCoreService:
    monkeypatch.setattr("caelus.speech.stt.is_whisper_model_cached", lambda _size: False)
    monkeypatch.setattr("caelus.speech.stt.is_cuda_available", lambda: False)
    svc = CaelusCoreService.__new__(CaelusCoreService)
    svc.cfg = SimpleNamespace(data_dir=tmp_path, speech=SpeechConfig())
    svc._tts_registry = None
    svc._voice_status_cache = None
    svc.saves = 0  # type: ignore[attr-defined]

    def _save() -> None:
        svc.saves += 1  # type: ignore[attr-defined]

    svc._save_config = _save
    return svc


def test_list_voice_packs_returns_all_four_and_tracks_installed_state(tmp_path: Path) -> None:
    packs = voice_packs.list_voice_packs(tmp_path, cfg_speech=SpeechConfig(), cosyvoice_available=False)
    by_id = {p["id"]: p for p in packs}
    assert set(by_id.keys()) == {"builtin_sapi5", "kokoro_neural", "piper_en_us", "cosyvoice_external"}
    assert by_id["builtin_sapi5"]["installed"] is True
    assert by_id["builtin_sapi5"]["downloadable"] is False
    assert by_id["kokoro_neural"]["recommended"] is True
    assert by_id["kokoro_neural"]["installed"] is False
    assert "package_installed" in by_id["kokoro_neural"]
    assert by_id["piper_en_us"]["installed"] is False
    assert by_id["cosyvoice_external"]["installed"] is False
    assert by_id["cosyvoice_external"]["downloadable"] is False

    # Create expected Kokoro files -> installed flips True
    (tmp_path / "kokoro-v1.0.int8.onnx").write_bytes(b"onnx")
    (tmp_path / "voices-v1.0.bin").write_bytes(b"voices")
    # Create expected Piper files -> installed flips True
    piper_bin = tmp_path / "piper" / "bin" / "piper"
    piper_voices = tmp_path / "piper" / "voices"
    piper_bin.mkdir(parents=True)
    piper_voices.mkdir(parents=True)
    (piper_bin / "piper.exe").write_bytes(b"MZ")
    (piper_voices / "en_US-lessac-medium.onnx").write_bytes(b"model")
    (piper_voices / "en_US-lessac-medium.onnx.json").write_text("{}", encoding="utf-8")

    updated = {p["id"]: p for p in voice_packs.list_voice_packs(tmp_path, cosyvoice_available=True)}
    assert updated["kokoro_neural"]["installed"] is True
    assert updated["piper_en_us"]["installed"] is True
    assert updated["cosyvoice_external"]["installed"] is True


def test_install_kokoro_neural_handles_allowed_redirect_and_cleans_part_files(tmp_path: Path) -> None:
    kokoro_bytes = b"kokoro-int8-model-bytes"
    voices_bytes = b"voices-bin-bytes"
    redirect_target = "https://objects.githubusercontent.com/caelus-test/kokoro-v1.0.int8.onnx"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/kokoro-v1.0.int8.onnx") and request.url.host == "github.com":
            return httpx.Response(302, headers={"location": redirect_target})
        if url == redirect_target:
            return httpx.Response(
                200,
                content=kokoro_bytes,
                headers={"content-length": str(len(kokoro_bytes))},
            )
        if url.endswith("/voices-v1.0.bin"):
            return httpx.Response(
                200,
                content=voices_bytes,
                headers={"content-length": str(len(voices_bytes))},
            )
        return httpx.Response(404)

    events: list[dict[str, Any]] = []
    res = asyncio.run(
        voice_packs.install_voice_pack(
            "kokoro_neural",
            tmp_path,
            progress_cb=events.append,
            transport=httpx.MockTransport(handler),
        )
    )
    assert res["pack_id"] == "kokoro_neural"
    assert res["status"] == "installed"
    assert res["provider"] == "builtin"
    assert (tmp_path / "kokoro-v1.0.int8.onnx").read_bytes() == kokoro_bytes
    assert (tmp_path / "voices-v1.0.bin").read_bytes() == voices_bytes
    assert list(tmp_path.rglob("*.part")) == []
    assert any(ev["status"] == "downloading" and ev["file"] == "kokoro-v1.0.int8.onnx" for ev in events)
    assert events[-1]["status"] == "installed"
    assert events[-1]["pack_id"] == "kokoro_neural"


def test_install_piper_en_us_extracts_zip_and_returns_resolved_paths(tmp_path: Path) -> None:
    zip_payload = _make_zip_bytes(
        {
            "piper/piper.exe": b"MZ-piper",
            "piper/espeak-ng-data/en": b"data",
        }
    )
    onnx_bytes = b"piper-onnx"
    cfg_bytes = b'{"audio": {"sample_rate": 22050}}'

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("piper_windows_amd64.zip"):
            return httpx.Response(200, content=zip_payload, headers={"content-length": str(len(zip_payload))})
        if url.endswith("en_US-lessac-medium.onnx"):
            return httpx.Response(200, content=onnx_bytes, headers={"content-length": str(len(onnx_bytes))})
        if url.endswith("en_US-lessac-medium.onnx.json"):
            return httpx.Response(200, content=cfg_bytes, headers={"content-length": str(len(cfg_bytes))})
        return httpx.Response(404)

    events: list[dict[str, Any]] = []
    res = asyncio.run(
        voice_packs.install_voice_pack(
            "piper_en_us",
            tmp_path,
            progress_cb=events.append,
            transport=httpx.MockTransport(handler),
        )
    )
    assert res["pack_id"] == "piper_en_us"
    assert res["status"] == "installed"
    assert res["provider"] == "piper"
    assert Path(res["paths"]["piper_binary_path"]).is_file()
    assert Path(res["paths"]["piper_model_path"]).read_bytes() == onnx_bytes
    assert Path(res["paths"]["piper_config_path"]).read_bytes() == cfg_bytes
    assert list(tmp_path.rglob("*.part")) == []
    assert list(tmp_path.rglob("*.zip")) == []
    assert any(ev["status"] == "extracting" for ev in events)
    assert events[-1]["status"] == "installed"


def test_security_blocks_non_allowlisted_host_and_http_redirect(tmp_path: Path) -> None:
    def evil_redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.example.com/payload.onnx"})

    with pytest.raises(ValueError, match="non-allowlisted"):
        asyncio.run(
            voice_packs.install_voice_pack(
                "kokoro_neural",
                tmp_path,
                transport=httpx.MockTransport(evil_redirect_handler),
            )
        )
    assert list(tmp_path.rglob("*.part")) == []

    with pytest.raises(ValueError, match="non-HTTPS"):
        voice_packs._validate_download_url("http://github.com/rhasspy/piper/file.zip")
    with pytest.raises(ValueError, match="non-allowlisted"):
        voice_packs._validate_download_url("https://evil.example.com/file")
    with pytest.raises(ValueError, match="direct IP"):
        voice_packs._validate_download_url("https://127.0.0.1/file")


def test_security_blocks_zip_slip_and_unknown_or_non_downloadable_pack(tmp_path: Path) -> None:
    zip_path = tmp_path / "malicious.zip"
    zip_path.write_bytes(_make_zip_bytes({"../escape.txt": b"pwned"}))
    dest_dir = tmp_path / "extract"
    with pytest.raises(ValueError, match="unsafe zip member"):
        voice_packs._safe_extract_zip(zip_path, dest_dir)
    assert not (tmp_path / "escape.txt").exists()

    with pytest.raises(ValueError, match="not downloadable"):
        asyncio.run(voice_packs.install_voice_pack("cosyvoice_external", tmp_path))
    with pytest.raises(ValueError, match="Unknown voice pack"):
        asyncio.run(voice_packs.install_voice_pack("bogus", tmp_path))


def test_service_install_voice_pack_updates_config_and_live_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = _make_service(tmp_path, monkeypatch)
    sentinel = object()
    svc._tts_registry = sentinel

    zip_payload = _make_zip_bytes({"piper/piper.exe": b"MZ-piper"})
    onnx_bytes = b"piper-onnx"
    cfg_bytes = b"{}"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("piper_windows_amd64.zip"):
            return httpx.Response(200, content=zip_payload)
        if url.endswith("en_US-lessac-medium.onnx"):
            return httpx.Response(200, content=onnx_bytes)
        if url.endswith("en_US-lessac-medium.onnx.json"):
            return httpx.Response(200, content=cfg_bytes)
        return httpx.Response(404)

    res = asyncio.run(
        svc.install_voice_pack(
            "piper_en_us",
            activate=True,
            transport=httpx.MockTransport(handler),
        )
    )
    assert res["pack_id"] == "piper_en_us"
    assert res["status"] == "installed"
    assert res["provider"] == "piper"
    assert svc.saves == 1  # type: ignore[attr-defined]
    assert svc.cfg.speech.tts_provider == "piper"
    assert svc.cfg.speech.piper_binary_path == res["paths"]["piper_binary_path"]
    assert svc.cfg.speech.piper_model_path == res["paths"]["piper_model_path"]
    assert svc._tts_registry is not sentinel

    providers = {p["name"]: p["available"] for p in res["providers"]}
    assert providers["piper"] is True
    assert res["voice_settings"]["tts_provider"] == "piper"
    listed_packs = {p["id"]: p for p in svc.list_voice_packs()["packs"]}
    assert listed_packs["piper_en_us"]["installed"] is True
    assert listed_packs["piper_en_us"]["active"] is True


def test_install_piper_allows_hf_co_xethub_redirect_and_blocks_spoofed_or_http(tmp_path: Path) -> None:
    zip_payload = _make_zip_bytes({"piper/piper.exe": b"MZ-piper"})
    onnx_bytes = b"piper-onnx-xethub"
    cfg_bytes = b'{"audio": {"sample_rate": 22050}}'
    redirect_target = "https://cas-bridge.xethub.hf.co/xet-bridge-us/en_US-lessac-medium.onnx"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("piper_windows_amd64.zip"):
            return httpx.Response(200, content=zip_payload, headers={"content-length": str(len(zip_payload))})
        if url.endswith("en_US-lessac-medium.onnx") and request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": redirect_target})
        if url == redirect_target:
            return httpx.Response(200, content=onnx_bytes, headers={"content-length": str(len(onnx_bytes))})
        if url.endswith("en_US-lessac-medium.onnx.json"):
            return httpx.Response(200, content=cfg_bytes, headers={"content-length": str(len(cfg_bytes))})
        return httpx.Response(404)

    res = asyncio.run(
        voice_packs.install_voice_pack(
            "piper_en_us",
            tmp_path,
            transport=httpx.MockTransport(handler),
        )
    )
    assert res["pack_id"] == "piper_en_us"
    assert res["status"] == "installed"
    assert Path(res["paths"]["piper_model_path"]).read_bytes() == onnx_bytes

    with pytest.raises(ValueError, match="non-allowlisted"):
        voice_packs._validate_download_url("https://evil-hf.co/file")
    with pytest.raises(ValueError, match="non-HTTPS"):
        voice_packs._validate_download_url("http://cas-bridge.xethub.hf.co/file")
