"""Offline tests verifying companion swarm wiring across Service, IPC, and MCP."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from caelus.core.service import CaelusCoreService
from caelus.ipc.client import PipeConnectionError
from caelus.ipc.protocol import Frame, FrameType
from caelus.ipc.server import NamedPipeServer
from caelus.tools.mcp_server import ERR_INVALID_PARAMS, CaelusMcpServer


class _FakeSupervisor:
    async def delegate_subtask(
        self,
        spec: Any,
        *,
        parent_session_id: str = "default",
        require_delegation_privilege: bool = True,
    ) -> Any:
        await asyncio.sleep(0.01)
        return SimpleNamespace(
            run_id=f"run-{spec.companion_id}",
            status="completed",
            output=f"{spec.companion_id}:{spec.target_role}:{spec.objective}",
            error=None,
        )


def _make_stub_service(emitted: List[tuple[str, Dict[str, Any]]]) -> CaelusCoreService:
    svc = object.__new__(CaelusCoreService)
    svc.subagent_supervisor = _FakeSupervisor()
    svc._event_sink = lambda name, data: emitted.append((name, data))
    return svc


async def test_service_run_companion_swarm_serializes_and_emits_events() -> None:
    emitted: List[tuple[str, Dict[str, Any]]] = []
    callback_events: List[Dict[str, Any]] = []
    svc = _make_stub_service(emitted)

    res = await svc.run_companion_swarm(
        tasks=[
            {"prompt": "scan docs", "companion_id": "thena", "role_id": "scholar"},
            {"prompt": "check arch"},
        ],
        max_concurrency=2,
        on_event=callback_events.append,
    )

    assert isinstance(res, dict)
    assert res["succeeded"] == 2 and res["failed"] == 0
    assert [o["task_id"] for o in res["outcomes"]] == ["task-1", "task-2"]
    assert res["outcomes"][1]["companion_id"] == "satura"
    assert res["outcomes"][1]["role_id"] == "companion"
    # JSON round-trip clean
    assert json.loads(json.dumps(res))["succeeded"] == 2

    ev_names = [name for name, _ in emitted]
    assert ev_names and all(n == "swarm_progress" for n in ev_names)
    ev_types = [data["event_type"] for _, data in emitted]
    assert ev_types[0] == "swarm_started"
    assert ev_types[-1] == "swarm_completed"
    assert len(callback_events) == len(emitted)


async def test_service_run_companion_swarm_validation() -> None:
    svc = _make_stub_service([])
    with pytest.raises(ValueError):
        await svc.run_companion_swarm([])
    with pytest.raises(ValueError):
        await svc.run_companion_swarm([{"prompt": f"t{i}"} for i in range(7)])


def test_ipc_server_run_swarm_valid_and_invalid() -> None:
    emitted: List[tuple[str, Dict[str, Any]]] = []
    svc = _make_stub_service(emitted)
    srv = NamedPipeServer(core_service=svc, user_sid="test-sid")

    written: List[Frame] = []
    done = threading.Event()

    def fake_write(_stream: Any, frame: Frame) -> None:
        written.append(frame)
        done.set()

    srv._write_frame = fake_write  # type: ignore[method-assign]

    try:
        # Invalid: empty tasks -> immediate -32602
        bad_frame = Frame(
            frame_type=FrameType.REQUEST,
            request_id=10,
            payload={"jsonrpc": "2.0", "id": 10, "method": "caelus.run_swarm", "params": {"tasks": []}},
        )
        srv._dispatch_rpc_request(object(), bad_frame)
        assert len(written) == 1
        assert written[0].payload_json()["error"]["code"] == -32602

        # Invalid: > 6 tasks -> immediate -32602
        written.clear()
        done.clear()
        too_many = Frame(
            frame_type=FrameType.REQUEST,
            request_id=11,
            payload={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "caelus.run_swarm",
                "params": {"tasks": [{"prompt": f"p{i}"} for i in range(7)]},
            },
        )
        srv._dispatch_rpc_request(object(), too_many)
        assert len(written) == 1
        assert written[0].payload_json()["error"]["code"] == -32602

        # Valid dispatch
        written.clear()
        done.clear()
        good_frame = Frame(
            frame_type=FrameType.REQUEST,
            request_id=12,
            payload={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "caelus.run_swarm",
                "params": {
                    "tasks": [{"prompt": "summarize", "companion_id": "luna", "role_id": "architect"}],
                    "max_concurrency": 2,
                },
            },
        )
        srv._dispatch_rpc_request(object(), good_frame)
        assert done.wait(timeout=5.0)
        resp = written[0].payload_json()
        assert resp["id"] == 12
        assert resp["result"]["succeeded"] == 1
        assert resp["result"]["outcomes"][0]["companion_id"] == "luna"
    finally:
        srv.stop()


class _MockMcpClient:
    def __init__(self, *, offline: bool = False) -> None:
        self.offline = offline
        self.calls: List[tuple[str, Dict[str, Any]]] = []

    def call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.calls.append((method, params or {}))
        if self.offline:
            raise PipeConnectionError("daemon offline")
        return {"swarm_id": "sw-1", "succeeded": 1, "failed": 0, "outcomes": []}

    def close(self) -> None:
        pass


def test_mcp_server_exposes_caelus_swarm_and_handles_offline() -> None:
    calls_seen: List[_MockMcpClient] = []

    def online_factory() -> _MockMcpClient:
        c = _MockMcpClient()
        calls_seen.append(c)
        return c

    reqs = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "caelus_swarm",
                    "arguments": {
                        "tasks": [{"prompt": "audit", "companion_id": "thena", "role_id": "scholar"}],
                        "max_concurrency": 2,
                    },
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "caelus_swarm", "arguments": {"tasks": []}},
            }
        ),
    ]
    out = io.StringIO()
    CaelusMcpServer(
        client_factory=online_factory,
        in_stream=io.StringIO("\n".join(reqs) + "\n"),
        out_stream=out,
    ).serve_stdio()
    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]

    tools = responses[0]["result"]["tools"]
    assert len(tools) == 6
    assert "caelus_swarm" in [t["name"] for t in tools]

    assert responses[1]["result"]["isError"] is False
    assert json.loads(responses[1]["result"]["content"][0]["text"])["swarm_id"] == "sw-1"
    assert calls_seen[0].calls == [
        (
            "caelus.run_swarm",
            {
                "tasks": [{"prompt": "audit", "companion_id": "thena", "role_id": "scholar"}],
                "max_concurrency": 2,
            },
        )
    ]
    assert responses[2]["error"]["code"] == ERR_INVALID_PARAMS

    # Offline daemon returns graceful isError
    out_off = io.StringIO()
    off_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "caelus_swarm", "arguments": {"tasks": [{"prompt": "hi"}]}},
        }
    )
    CaelusMcpServer(
        client_factory=lambda: _MockMcpClient(offline=True),
        in_stream=io.StringIO(off_req + "\n"),
        out_stream=out_off,
    ).serve_stdio()
    off_resp = json.loads(out_off.getvalue().strip())
    assert off_resp["result"]["isError"] is True
    assert off_resp["result"]["content"][0]["text"].startswith("CAELUS daemon is not running or unreachable:")
