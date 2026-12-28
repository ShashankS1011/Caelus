"""Targeted regression tests for PASS-V2-15-SWARM-FIX-BACKEND."""

from __future__ import annotations

import asyncio
import http.client
import json
import math
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from caelus.automation.event_triggers import EventTriggerEngine, OSEvent, TriggerRule
from caelus.config import CaelusConfig
from caelus.core.service import CaelusCoreService
from caelus.gateway.openai_server import CaelusOpenAIServer
from caelus.ipc.server import _safe_float
from caelus.memory.ambient_timeline import AmbientTimelineStore
from caelus.security.audit_ledger import AuditLedger
from caelus.speech.tts_providers import CosyVoiceTTSProvider, PiperTTSProvider
from caelus.tools.mcp_presets import build_mcp_server_entry
from caelus.tools.mcp_server import CaelusMcpServer


def _make_service(tmp_path: Path) -> CaelusCoreService:
    cfg = CaelusConfig(data_dir=tmp_path, workspace_root=tmp_path)
    ledger = AuditLedger(log_path=tmp_path / "audit.jsonl", auto_verify=False)
    return CaelusCoreService(cfg=cfg, audit_ledger=ledger, enforce_mutex=False)


def test_openai_server_security_guards() -> None:
    class _StubClient:
        def health_check(self):
            return {"status": "ok"}

        def stream_turn(self, **kwargs):
            return iter(["ok"])

        def close(self):
            pass

    with pytest.raises(ValueError, match="non-loopback"):
        CaelusOpenAIServer(host="0.0.0.0", port=0, client_factory=_StubClient, api_key=None)

    srv = CaelusOpenAIServer(host="127.0.0.1", port=0, client_factory=_StubClient, api_key="secret")
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        # Non-JSON Content-Type -> 415
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b"{}",
                headers={"Content-Type": "text/plain", "Authorization": "Bearer secret"},
            )
            assert conn.getresponse().status == 415
        finally:
            conn.close()

        # Foreign Origin -> 403
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://evil.example",
                    "Authorization": "Bearer secret",
                },
            )
            assert conn.getresponse().status == 403
        finally:
            conn.close()

        # Non-ASCII Bearer token -> 401 without crashing
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b"{}",
                headers={"Content-Type": "application/json", "Authorization": "Bearer p\u00e4ss"},
            )
            assert conn.getresponse().status == 401
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_mcp_tool_swarm_strict_validation_and_timeout() -> None:
    seen_timeout: list[float | None] = []

    class _StubClient:
        def call(self, method, params=None, timeout=None):
            seen_timeout.append(timeout)
            return {"succeeded": 1, "failed": 0, "outcomes": []}

        def close(self):
            pass

    srv = CaelusMcpServer(client_factory=_StubClient)

    bad_key = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "caelus_swarm", "arguments": {"tasks": [{"prompt": "hi", "allowed_tools": ["x"]}]}},
        }
    )
    assert bad_key["error"]["code"] == -32602

    bad_tmo = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "caelus_swarm", "arguments": {"tasks": [{"prompt": "hi", "timeout_s": math.inf}]}},
        }
    )
    assert bad_tmo["error"]["code"] == -32602

    ok = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "caelus_swarm", "arguments": {"tasks": [{"prompt": "hi", "timeout_s": 10}]}},
        }
    )
    assert ok["result"]["isError"] is False
    assert seen_timeout == [185.0]


def test_tts_providers_validation_guards(tmp_path: Path) -> None:
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"fake")
    fake_bin = tmp_path / "piper"
    fake_bin.write_bytes(b"fake")
    piper = PiperTTSProvider(binary_path=str(fake_bin), model_path=str(model))
    with pytest.raises(ValueError, match="numeric"):
        piper.synthesize("hello", voice_id="--output_file")
    with pytest.raises(ValueError, match="speed"):
        piper.synthesize("hello", speed=float("nan"))

    with pytest.raises(ValueError, match="endpoint"):
        CosyVoiceTTSProvider(endpoint="/inference_sft?evil=1")
    cosy = CosyVoiceTTSProvider(transport=lambda *a: (200, b"wav"))
    with pytest.raises(ValueError, match="speed"):
        cosy.synthesize("hello", speed=float("nan"))


def test_mcp_presets_env_and_workspace_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not allowed"):
        build_mcp_server_entry("playwright", env_overrides={"NODE_OPTIONS": "--inspect"}, allow_disabled=True)
    with pytest.raises(ValueError, match="workspace_root"):
        build_mcp_server_entry("filesystem", workspace_root=tmp_path.anchor, allow_disabled=True)
    entry = build_mcp_server_entry("filesystem", workspace_root=tmp_path, allow_disabled=True)
    assert entry["args"][-1] == str(tmp_path.resolve())


def test_event_triggers_safe_template_and_cooldown() -> None:
    rule = TriggerRule(
        rule_id="safe_fmt",
        name="Safe",
        event_kind="build_failed",
        prompt_template="App={source_app.__class__} Kind={kind} Msg={summary}",
        cooldown_seconds=60.0,
    )
    eng = EventTriggerEngine(rules=[rule], clock=lambda: 100.0)
    ev = OSEvent(kind="build_failed", source_app="cargo", window_title="w", summary="err")
    out = eng.evaluate(ev)
    assert len(out) == 1
    assert out[0].prompt == "App={source_app.__class__} Kind=build_failed Msg=err"

    # Raising inside custom template rendering must not burn cooldown
    calls = {"n": 0}

    def _flaky_sub(tmpl, fields):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return "ok"

    eng2 = EventTriggerEngine(rules=[rule], clock=lambda: 200.0)
    with patch("caelus.automation.event_triggers._render_prompt_template", side_effect=_flaky_sub):
        with pytest.raises(RuntimeError, match="boom"):
            eng2.evaluate(ev)
        out2 = eng2.evaluate(ev)
    assert len(out2) == 1 and out2[0].prompt == "ok"


def test_ambient_timeline_nested_secret_scrub_and_like_escape(tmp_path: Path) -> None:
    store = AmbientTimelineStore(tmp_path / "amb.db")
    try:
        store.record_event(
            app_name="vscode",
            window_title="main.py",
            event_kind="clipboard",
            summary_text="100%_literal token check",
            metadata={"nested": [{"api_key": "sk-supersecret123456"}, ["Bearer abcdefghijkl"]]},
        )
        rows = store.search(query="100%_literal")
        assert len(rows) == 1
        assert rows[0].metadata["nested"][0]["api_key"] == "[REDACTED]"
        assert rows[0].metadata["nested"][1][0] == "Bearer [REDACTED]"
        assert store.search(query="100X_literal") == []
    finally:
        store.close()


def test_safe_float_timeline_jsonl_and_swarm_timeout(tmp_path: Path) -> None:
    assert _safe_float(12.5, 1.0, 0.0, 100.0) == 12.5
    for bad in (True, False, float("nan"), float("inf"), "abc", -1.0, 200.0):
        with pytest.raises(ValueError):
            _safe_float(bad, 1.0, 0.0, 100.0)

    svc = _make_service(tmp_path)
    try:
        svc.record_turn_timeline({"total_ms": 42.0, "first_token_ms": 12.0})
        tl_path = tmp_path / "logs" / "turn_timeline.jsonl"
        assert tl_path.is_file()
        rec = json.loads(tl_path.read_text(encoding="utf-8").strip())
        assert rec["total_ms"] == 42.0

        svc.subagent_supervisor = object()
        with pytest.raises(ValueError, match="timeout_s"):
            asyncio.run(svc.run_companion_swarm([{"prompt": "hi", "timeout_s": float("inf")}]))
    finally:
        svc.audit_ledger.close()
