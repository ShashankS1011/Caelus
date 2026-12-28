"""Offline unit tests for CaelusOpenAIServer (`caelus serve`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import pytest

from caelus import __version__
from caelus.gateway.openai_server import CaelusOpenAIServer
from caelus.ipc.client import PipeConnectionError


class _FakeClient:
    def __init__(
        self,
        *,
        online: bool = True,
        chunks: Optional[List[str]] = None,
        calls: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._online = online
        self._chunks = chunks if chunks is not None else ["Hello", " from ", "Orbita"]
        self._calls = calls

    def health_check(self) -> Dict[str, Any]:
        if not self._online:
            raise PipeConnectionError("Daemon offline")
        return {"status": "running", "version": __version__}

    def stream_turn(
        self,
        prompt: str,
        session_id: str = "default",
        companion_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        if not self._online:
            raise PipeConnectionError("Daemon offline")
        if self._calls is not None:
            self._calls.append(
                {"prompt": prompt, "session_id": session_id, "companion_id": companion_id}
            )
        for chunk in self._chunks:
            yield chunk

    def close(self) -> None:
        pass


@contextmanager
def _running_server(*, client_factory, api_key: Optional[str] = None) -> Iterator[str]:
    server = CaelusOpenAIServer(
        host="127.0.0.1",
        port=0,
        client_factory=client_factory,
        api_key=api_key,
    )
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()


def _http_json(url: str, *, method: str = "GET", body: Any = None, headers: Optional[Dict[str, str]] = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_and_models_endpoints() -> None:
    with _running_server(client_factory=lambda: _FakeClient(online=True)) as base:
        status, health = _http_json(f"{base}/health")
        assert status == 200
        assert health == {"status": "ok", "version": __version__, "daemon_online": True}

        status, models = _http_json(f"{base}/v1/models")
        assert status == 200
        assert models["object"] == "list"
        ids = {m["id"] for m in models["data"]}
        assert ids == {
            "caelus-local",
            "caelus-satura",
            "caelus-thena",
            "caelus-luna",
            "caelus-orbita",
        }


def test_chat_completions_non_streaming_routes_orbita() -> None:
    calls: List[Dict[str, Any]] = []
    with _running_server(client_factory=lambda: _FakeClient(calls=calls)) as base:
        status, resp = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "model": "caelus-orbita",
                "messages": [{"role": "user", "content": "Say hi"}],
                "stream": False,
            },
        )
        assert status == 200
        assert resp["object"] == "chat.completion"
        assert resp["model"] == "caelus-orbita"
        assert resp["choices"][0]["message"] == {
            "role": "assistant",
            "content": "Hello from Orbita",
        }
        assert resp["choices"][0]["finish_reason"] == "stop"
        assert calls[0]["companion_id"] == "orbita"
        assert calls[0]["prompt"] == "Say hi"


def test_chat_completions_streaming_emits_sse_done() -> None:
    with _running_server(client_factory=lambda: _FakeClient(chunks=["Alpha", "Beta"])) as base:
        payload = json.dumps(
            {
                "model": "caelus-thena",
                "messages": [{"role": "user", "content": "Stream"}],
                "stream": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")

        data_lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        assert data_lines[-1] == "[DONE]"
        frames = [json.loads(item) for item in data_lines[:-1]]
        assert all(f["object"] == "chat.completion.chunk" for f in frames)
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        assert text == "AlphaBeta"
        assert frames[-1]["choices"][0]["finish_reason"] == "stop"


def test_bearer_auth_and_error_paths() -> None:
    token = "test_" + "tok_" + "alpha99"
    with _running_server(client_factory=lambda: _FakeClient(), api_key=token) as base:
        # /health remains unauthenticated
        status, health = _http_json(f"{base}/health")
        assert status == 200
        assert health["daemon_online"] is True

        # Missing / wrong token -> 401
        for hdrs in ({}, {"Authorization": "Bearer wrong-token"}):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _http_json(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "caelus-local", "messages": [{"role": "user", "content": "hi"}]},
                    headers=hdrs,
                )
            assert exc_info.value.code == 401

        # Valid token succeeds
        auth_hdr = {"Authorization": f"Bearer {token}"}
        status, ok = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"model": "caelus-local", "messages": [{"role": "user", "content": "hi"}]},
            headers=auth_hdr,
        )
        assert status == 200
        assert ok["choices"][0]["message"]["content"] == "Hello from Orbita"

        # Invalid JSON -> 400
        bad_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=b"{not-json",
            method="POST",
            headers={**auth_hdr, "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert exc_info.value.code == 400

        # Missing messages -> 400
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "caelus-local"},
                headers=auth_hdr,
            )
        assert exc_info.value.code == 400


def test_daemon_unreachable_returns_503_and_health_false() -> None:
    with _running_server(client_factory=lambda: _FakeClient(online=False)) as base:
        status, health = _http_json(f"{base}/health")
        assert status == 200
        assert health["daemon_online"] is False

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "caelus-local", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert exc_info.value.code == 503
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_body["error"]["type"] == "service_unavailable"
