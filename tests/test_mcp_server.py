"""Offline unit tests for CAELUS zero-dependency stdio MCP server."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, Iterator, List, Optional

from caelus import __version__
from caelus.cli import handle_mcp_command
from caelus.ipc.client import PipeConnectionError
from caelus.tools.mcp_server import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    CaelusMcpServer,
)


class _FakeClient:
    def __init__(self, *, fail_exc: Optional[BaseException] = None) -> None:
        self.fail_exc = fail_exc
        self.calls: List[tuple[str, Any]] = []
        self.closed = False

    def health_check(self) -> Dict[str, Any]:
        self.calls.append(("health_check", {}))
        if self.fail_exc is not None:
            raise self.fail_exc
        return {"status": "ok", "version": __version__}

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self.calls.append((method, params or {}))
        if self.fail_exc is not None:
            raise self.fail_exc
        return {"records": [{"id": "m1", "content": "remembered note"}]}

    def list_mcp_tools(self) -> List[Dict[str, Any]]:
        self.calls.append(("list_mcp_tools", {}))
        if self.fail_exc is not None:
            raise self.fail_exc
        return [{"name": "fs_read", "server_name": "local"}]

    def stream_turn(
        self,
        prompt: str,
        session_id: str = "default",
        companion_id: Optional[str] = None,
        role_id: Optional[str] = None,
        approval_callback: Any = None,
    ) -> Iterator[str]:
        self.calls.append(
            (
                "stream_turn",
                {
                    "prompt": prompt,
                    "session_id": session_id,
                    "companion_id": companion_id,
                    "role_id": role_id,
                },
            )
        )
        if self.fail_exc is not None:
            raise self.fail_exc
        yield "Hello "
        yield "from CAELUS"

    def close(self) -> None:
        self.closed = True


def _run_session(
    requests: List[str],
    *,
    client_factory=None,
    uia_inspect_fn=None,
) -> tuple[int, List[Dict[str, Any]], str]:
    in_buf = io.StringIO("\n".join(requests) + "\n")
    out_buf = io.StringIO()
    server = CaelusMcpServer(
        client_factory=client_factory or (lambda: _FakeClient()),
        uia_inspect_fn=uia_inspect_fn
        or (
            lambda max_elements=40: json.dumps(
                {
                    "window_title": "Notepad",
                    "hwnd": 100,
                    "pid": 200,
                    "elements": [
                        {
                            "name": "Save",
                            "control_type": "Button",
                            "is_password": False,
                            "rect": [10, 20, 80, 40],
                        },
                        {
                            "name": "super-secret-value",
                            "control_type": "Edit",
                            "is_password": True,
                            "rect": [10, 50, 200, 70],
                        },
                    ],
                }
            )
        ),
        in_stream=in_buf,
        out_stream=out_buf,
    )
    code = server.serve_stdio()
    raw_out = out_buf.getvalue()
    lines = [line for line in raw_out.splitlines() if line.strip()]
    parsed = [json.loads(line) for line in lines]
    for msg in parsed:
        assert msg["jsonrpc"] == "2.0"
        assert "result" in msg or "error" in msg
    return code, parsed, raw_out


def test_handshake_ping_and_tools_list() -> None:
    reqs = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
    ]
    code, responses, _ = _run_session(reqs)
    assert code == 0
    assert len(responses) == 3  # notification emitted zero output

    init_res = responses[0]
    assert init_res["id"] == 1
    assert init_res["result"]["protocolVersion"] == "2024-11-05"
    assert init_res["result"]["capabilities"] == {"tools": {}}
    assert init_res["result"]["serverInfo"] == {"name": "caelus", "version": __version__}

    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools = responses[2]["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == [
        "caelus_health",
        "caelus_memory_search",
        "caelus_uia_inspect",
        "caelus_list_tools",
        "caelus_ask",
        "caelus_swarm",
    ]
    for tool in tools:
        assert isinstance(tool["description"], str) and tool["description"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)


def test_tools_call_all_five_tools() -> None:
    clients: List[_FakeClient] = []

    def factory() -> _FakeClient:
        c = _FakeClient()
        clients.append(c)
        return c

    reqs = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "caelus_health", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "caelus_memory_search", "arguments": {"query": "note"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "caelus_uia_inspect",
                    "arguments": {"window_title": "notepad", "max_elements": 15},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "caelus_list_tools", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "caelus_ask",
                    "arguments": {"prompt": "hi", "companion": "satura", "role": "scholar"},
                },
            }
        ),
    ]
    code, responses, _ = _run_session(reqs, client_factory=factory)
    assert code == 0
    assert len(responses) == 5
    assert all(r["result"]["isError"] is False for r in responses)

    health_data = json.loads(responses[0]["result"]["content"][0]["text"])
    assert health_data == {"status": "ok", "version": __version__}

    mem_data = json.loads(responses[1]["result"]["content"][0]["text"])
    assert mem_data["records"][0]["id"] == "m1"
    assert clients[1].calls == [("caelus.query_memory", {"query": "note", "limit": 5})]

    uia_data = json.loads(responses[2]["result"]["content"][0]["text"])
    assert uia_data["matched"] is True
    assert uia_data["elements"][0]["name"] == "Save"
    assert uia_data["elements"][1]["is_password"] is True
    assert uia_data["elements"][1]["name"] == ""  # redacted

    list_data = json.loads(responses[3]["result"]["content"][0]["text"])
    assert list_data == [{"name": "fs_read", "server_name": "local"}]

    assert responses[4]["result"]["content"][0]["text"] == "Hello from CAELUS"
    assert clients[3].calls == [
        (
            "stream_turn",
            {
                "prompt": "hi",
                "session_id": "mcp-server",
                "companion_id": "satura",
                "role_id": "scholar",
            },
        )
    ]
    assert all(c.closed for c in clients)


def test_uia_inspect_window_title_mismatch() -> None:
    req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "caelus_uia_inspect", "arguments": {"window_title": "Calculator"}},
        }
    )
    code, responses, _ = _run_session([req])
    assert code == 0
    payload = json.loads(responses[0]["result"]["content"][0]["text"])
    assert payload["matched"] is False
    assert payload["elements"] == []


def test_daemon_offline_returns_is_error_without_crashing() -> None:
    def offline_factory() -> _FakeClient:
        return _FakeClient(fail_exc=PipeConnectionError("pipe missing"))

    reqs = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "caelus_health", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "caelus_memory_search", "arguments": {"query": "abc"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "caelus_list_tools", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "caelus_ask", "arguments": {"prompt": "hello"}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "ping"}),
    ]
    code, responses, _ = _run_session(reqs, client_factory=offline_factory)
    assert code == 0
    assert len(responses) == 5
    for resp in responses[:4]:
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"]
        assert text.startswith("CAELUS daemon is not running or unreachable:")
    assert responses[4]["result"] == {}


def test_protocol_error_codes() -> None:
    reqs = [
        "{not-json",
        json.dumps({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "unknown/method"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "caelus_memory_search", "arguments": {}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "caelus_ask", "arguments": {"prompt": ""}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "caelus_memory_search", "arguments": {"query": "x", "limit": True}},
            }
        ),
    ]
    code, responses, _ = _run_session(reqs)
    assert code == 0
    codes = [r["error"]["code"] for r in responses]
    assert codes == [
        ERR_PARSE,
        ERR_INVALID_REQUEST,
        ERR_METHOD_NOT_FOUND,
        ERR_INVALID_PARAMS,
        ERR_INVALID_PARAMS,
        ERR_INVALID_PARAMS,
        ERR_INVALID_PARAMS,
    ]


def test_cli_handle_mcp_serve_dispatch(monkeypatch) -> None:
    in_buf = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 42, "method": "ping"}) + "\n")
    out_buf = io.StringIO()
    monkeypatch.setattr("sys.stdin", in_buf)
    monkeypatch.setattr("sys.stdout", out_buf)

    exit_code = handle_mcp_command(["serve"])
    assert exit_code == 0
    lines = [line for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"jsonrpc": "2.0", "id": 42, "result": {}}
