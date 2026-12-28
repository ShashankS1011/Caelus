"""Offline tests for PASS-V2-13 lazy keyring, voice-status cache, and Phase 2 lazy IPC wiring."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from caelus.config import CaelusConfig
from caelus.core.service import CaelusCoreService
from caelus.ipc.protocol import Frame, FrameType
from caelus.ipc.server import NamedPipeServer
from caelus.security.audit_ledger import AuditLedger


def _make_service(tmp_path: Path) -> CaelusCoreService:
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    ledger = AuditLedger(log_path=tmp_path / "audit.jsonl", auto_verify=False)
    return CaelusCoreService(cfg=cfg, audit_ledger=ledger, enforce_mutex=False)


def _rpc_dispatch(server: NamedPipeServer, method: str, params: dict | None = None, req_id: int = 1) -> dict:
    captured: list[Frame] = []
    with patch.object(server, "_write_frame", side_effect=lambda _s, f: captured.append(f) or True):
        req = Frame(
            frame_type=FrameType.REQUEST,
            request_id=req_id,
            payload={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
        )
        server._dispatch_rpc_request(object(), req)
    assert len(captured) == 1
    return captured[0].payload_json()


def test_config_does_not_eagerly_import_keyring() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, caelus.config; assert 'keyring' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_phase2_slots_start_none_and_lazy_wire_via_service_and_ipc(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        assert svc._ambient_store is None
        assert svc._workflow_miner is None
        assert svc._tts_registry is None
        assert svc._event_trigger_engine is None

        tts_direct = svc.list_tts_providers()
        names = {p["name"] for p in tts_direct["providers"]}
        assert {"builtin", "piper", "cosyvoice"}.issubset(names)
        assert svc._tts_registry is not None

        amb_direct = svc.query_ambient(query="alpha", limit=5)
        assert amb_direct == {"events": [], "count": 0}
        assert svc._ambient_store is not None

        wf_direct = svc.discover_workflows(min_occurrences=2, since_hours=24.0)
        assert wf_direct == {"suggestions": [], "count": 0}
        assert svc._workflow_miner is not None

        ev_direct = svc.evaluate_os_event(
            kind="build_failed",
            source_app="cargo",
            window_title="CAELUS",
            summary="error[E0425]: cannot find value",
        )
        assert ev_direct["count"] == 1
        assert ev_direct["actions"][0]["rule_id"] == "build_failure_triage"
        assert svc._event_trigger_engine is not None

        srv = NamedPipeServer(core_service=svc, pipe_name=r"\\.\pipe\caelus-test-unused")
        assert _rpc_dispatch(srv, "caelus.list_tts_providers")["result"]["providers"]
        assert _rpc_dispatch(srv, "caelus.query_ambient", {"query": "", "limit": 5})["result"]["count"] == 0
        assert _rpc_dispatch(srv, "caelus.discover_workflows", {"min_occurrences": 3})["result"]["count"] == 0
        ev_rpc = _rpc_dispatch(
            srv,
            "caelus.evaluate_os_event",
            {
                "kind": "file_dropped",
                "source_app": "filesystem",
                "window_title": "Downloads",
                "summary": "New file dropped: report.pdf",
            },
        )
        assert ev_rpc["result"]["count"] == 1
        assert ev_rpc["result"]["actions"][0]["rule_id"] == "downloads_file_drop"

        bad_ev = _rpc_dispatch(srv, "caelus.evaluate_os_event", {"kind": "unknown_kind", "source_app": "x"})
        assert bad_ev["error"]["code"] == -32602
    finally:
        if svc._ambient_store is not None:
            svc._ambient_store.close()
        svc.audit_ledger.close()


def test_stop_closes_ambient_store_when_initialized(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    store = svc._ensure_ambient_store()
    assert store._closed is False
    svc._running = True
    asyncio.run(svc.stop())
    assert store._closed is True
    assert svc._ambient_store is None


def test_get_voice_status_caches_within_ttl(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    inst_count = 0

    class _FakeTTS:
        def __init__(self, **kwargs) -> None:
            nonlocal inst_count
            inst_count += 1

        def get_diagnostics(self) -> dict:
            return {"kokoro_available": False}

    try:
        with patch("caelus.speech.tts.TextToSpeech", _FakeTTS):
            first = svc.get_voice_status()
            second = svc.get_voice_status()
        assert first["tts"] == {"kokoro_available": False}
        assert second["tts"] == {"kokoro_available": False}
        assert inst_count == 1

        # Cache invalidates when voice settings update
        svc._save_config = lambda: None  # type: ignore[method-assign]
        svc.update_voice_settings({"tts_speed": 1.1})
        with patch("caelus.speech.tts.TextToSpeech", _FakeTTS):
            svc.get_voice_status()
        assert inst_count == 2
    finally:
        svc.audit_ledger.close()
